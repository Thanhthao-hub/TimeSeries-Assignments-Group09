import pandas as pd
from pathlib import Path
from zipfile import ZipFile

# Đường dẫn project
ROOT = Path(__file__).resolve().parents[2]

# Dữ liệu điện gốc
FILE = ROOT / "data" / "raw" / "electricityloaddiagrams20112014.zip"

# Các biến thống kê
total_rows = 0
missing_values = 0
zero_values = 0
negative_values = 0

load_parts = []

# Đọc trực tiếp file TXT bên trong ZIP
with ZipFile(FILE) as z:

    txt_file = next(
        name for name in z.namelist()
        if name.endswith("/LD2011_2014.txt")
        or name == "LD2011_2014.txt"
    )

    with z.open(txt_file) as f:

        # Đọc từng phần để tiết kiệm RAM
        reader = pd.read_csv(
            f,
            sep=";",
            decimal=",",
            chunksize=10000
        )

        for chunk in reader:

            # Đổi tên cột thời gian
            chunk = chunk.rename(
                columns={chunk.columns[0]: "datetime"}
            )

            # Chuẩn hóa kiểu dữ liệu thời gian
            chunk["datetime"] = pd.to_datetime(
                chunk["datetime"],
                format="%Y-%m-%d %H:%M:%S"
            )

            # Các cột tải điện
            customers = chunk.drop(columns="datetime")

            # Kiểm tra dữ liệu
            total_rows += len(chunk)

            missing_values += customers.isna().sum().sum()

            zero_values += (customers == 0).sum().sum()

            negative_values += (customers < 0).sum().sum()

            # Tổng tải điện tại từng thời điểm
            total_load = customers.sum(
                axis=1,
                min_count=customers.shape[1]
            )

            part = pd.DataFrame({
                "datetime": chunk["datetime"],
                "load": total_load
            })

            load_parts.append(part)

# Gộp các phần dữ liệu
load = pd.concat(load_parts, ignore_index=True)

# Kiểm tra thông tin tổng quan
print("=== THONG TIN DU LIEU ===")
print("So dong:", total_rows)
print("So cot:", customers.shape[1] + 1)
print("So khach hang:", customers.shape[1])
print("Bat dau:", load["datetime"].min())
print("Ket thuc:", load["datetime"].max())

# Kiểm tra chất lượng
print("\n=== CHAT LUONG DU LIEU ===")
print("So gia tri thieu:", missing_values)
print("So gia tri bang 0:", zero_values)
print("So gia tri am:", negative_values)
print("So moc thoi gian trung:", load["datetime"].duplicated().sum())
print("So moc tong tai bang 0:", (load["load"] == 0).sum())

# Kiểm tra tần suất thời gian
load = load.sort_values("datetime")

print("\n=== TAN SUAT THOI GIAN ===")
print(load["datetime"].diff().value_counts())

expected_time = pd.date_range(
    start=load["datetime"].min(),
    end=load["datetime"].max(),
    freq="15min"
)

missing_time = expected_time.difference(load["datetime"])

print("So moc du kien:", len(expected_time))
print("So moc bi thieu:", len(missing_time))

# Thống kê mô tả tải điện
print("\n=== THONG KE TAI DIEN (kW) ===")
print(load["load"].describe().round(2))

# Xem dữ liệu sau khi tổng hợp
print("\n=== 5 DONG DAU ===")
print(load.head())

# Kiểm tra các thời điểm tổng tải điện bằng 0
print("\n=== CAC MOC TONG TAI DIEN BANG 0 ===")
print(load.loc[load["load"] == 0].to_string(index=False))

# Thống kê tải điện theo năm
print("\n=== THONG KE TAI DIEN THEO NAM (kW) ===")

annual_stats = load.groupby(
    load["datetime"].dt.year
)["load"].agg(["count", "mean", "std", "min", "max"])

print(annual_stats.round(2))

# Kiểm tra các thời điểm có tải điện thấp nhất
print("\n=== 10 QUAN SAT TAI DIEN THAP NHAT ===")

print(
    load.nsmallest(10, "load").to_string(index=False)
)

# Kiểm tra các thời điểm có tải điện cao nhất
print("\n=== 10 QUAN SAT TAI DIEN CAO NHAT ===")

print(
    load.nlargest(10, "load").to_string(index=False)
)
# Chuyển datetime thành chỉ mục thời gian
load = load.set_index("datetime").sort_index()

# Tổng hợp tải điện theo giờ
hourly_load = load["load"].resample(
    "h",
    closed="left",
    label="left"
).agg(["mean", "count"])

# Đổi tên các cột
hourly_load = hourly_load.rename(
    columns={
        "mean": "load",
        "count": "observations"
    }
)

# Chỉ giữ các giờ có đủ 4 quan sát
hourly_load = hourly_load[
    hourly_load["observations"] == 4
].copy()

# Giữ khoảng thời gian trùng với dữ liệu thời tiết
hourly_load = hourly_load.loc[
    "2012-01-01 00:00:00":"2014-12-31 23:00:00"
]

hourly_load = hourly_load.drop(columns="observations")
hourly_load = hourly_load.reset_index()

# Kiểm tra dữ liệu sau Resampling
print("\n=== THONG TIN TAI DIEN THEO GIO ===")
print("Kich thuoc:", hourly_load.shape)
print("Bat dau:", hourly_load["datetime"].min())
print("Ket thuc:", hourly_load["datetime"].max())

print("\n=== TAN SUAT THEO GIO ===")
print(hourly_load["datetime"].diff().value_counts())

print("\n=== GIA TRI THIEU THEO GIO ===")
print(hourly_load.isna().sum())

print("\n=== THONG KE TAI DIEN THEO GIO (kW) ===")
print(hourly_load["load"].describe().round(2))

print("\n=== 5 QUAN SAT THEO GIO DAU TIEN ===")
print(hourly_load.head())

print("\n=== 10 QUAN SAT THEO GIO THAP NHAT ===")
print(hourly_load.nsmallest(10, "load").to_string(index=False))
# Đồng bộ múi giờ và xử lý DST
hourly_load_utc = hourly_load.set_index("datetime").copy()

# Xác định múi giờ của dữ liệu điện
local_time = hourly_load_utc.index.tz_localize(
    "Europe/Lisbon",
    ambiguous="NaT",
    nonexistent="NaT"
)

# Xác định các thời điểm bị ảnh hưởng bởi DST
dst_mask = local_time.isna()

print("\n=== QUAN SAT BI ANH HUONG BOI DST ===")
print(hourly_load_utc.loc[dst_mask])

print("So moc bi anh huong boi DST:", dst_mask.sum())

# Loại bỏ các timestamp không xác định được chính xác
hourly_load_utc = hourly_load_utc.loc[~dst_mask].copy()

# Chuyển sang UTC
hourly_load_utc.index = local_time[~dst_mask].tz_convert("UTC")

hourly_load_utc = hourly_load_utc.sort_index()

# Tạo lưới thời gian UTC liên tục
utc_range = pd.date_range(
    start="2012-01-01 00:00:00",
    end="2014-12-31 23:00:00",
    freq="h",
    tz="UTC"
)

hourly_load_utc = hourly_load_utc.reindex(utc_range)

hourly_load_utc.index.name = "datetime"

# Đánh dấu các giá trị cần bổ sung
hourly_load_utc["was_imputed"] = hourly_load_utc["load"].isna()

print("\n=== MOC THIEU TAI DIEN (UTC) ===")

print(
    hourly_load_utc.loc[
        hourly_load_utc["was_imputed"]
    ]
)

# Điền giá trị thiếu bằng dữ liệu quá khứ
hourly_load_utc["load"] = hourly_load_utc["load"].ffill()

# Kiểm tra dữ liệu sau khi đồng bộ
print("\n=== THONG TIN TAI DIEN UTC ===")

print("Kich thuoc:", hourly_load_utc.shape)
print("Bat dau:", hourly_load_utc.index.min())
print("Ket thuc:", hourly_load_utc.index.max())
print("Mui gio:", hourly_load_utc.index.tz)

print(
    "So quan sat duoc dien:",
    hourly_load_utc["was_imputed"].sum()
)

print("\n=== GIA TRI THIEU SAU KHI DIEN ===")
print(hourly_load_utc.isna().sum())

print("\n=== TAN SUAT THOI GIAN (UTC) ===")
print(hourly_load_utc.index.to_series().diff().value_counts())

print("\n=== THONG KE TAI DIEN SAU XU LY DST (kW) ===")
print(hourly_load_utc["load"].describe().round(2))

print("\n=== 5 DONG DAU ===")
print(hourly_load_utc.head())
# Đọc dữ liệu thời tiết
weather_file = ROOT / "data" / "raw" / "weather.csv"

weather = pd.read_csv(weather_file)

# Chuẩn hóa timestamp thời tiết về UTC
weather["datetime"] = pd.to_datetime(
    weather["datetime"],
    utc=True
)

weather = weather.set_index("datetime").sort_index()

# Lựa chọn các biến thời tiết
weather = weather[
    ["temperature", "humidity", "wind_speed"]
]

# Kiểm tra sự tương ứng giữa hai nguồn dữ liệu
print("\n=== DOI CHIEU MOC THOI GIAN ===")

print(
    "So moc dien:",
    len(hourly_load_utc)
)

print(
    "So moc thoi tiet:",
    len(weather)
)

print(
    "So moc trung khop:",
    len(hourly_load_utc.index.intersection(weather.index))
)

print(
    "So moc dien khong khop:",
    len(hourly_load_utc.index.difference(weather.index))
)

print(
    "So moc thoi tiet khong khop:",
    len(weather.index.difference(hourly_load_utc.index))
)

# Kiểm tra hai nguồn có cùng lưới thời gian
if not hourly_load_utc.index.equals(weather.index):
    raise ValueError("Moc thoi gian dien va thoi tiet khong khop.")

# Tích hợp dữ liệu theo timestamp
df = hourly_load_utc.join(
    weather,
    how="inner",
    validate="one_to_one"
)

# Sắp xếp các thuộc tính
df = df[
    [
        "load",
        "temperature",
        "humidity",
        "wind_speed",
        "was_imputed"
    ]
]

# Chuyển chỉ mục thời gian thành cột
df = df.reset_index()

# Kiểm tra dataset sau tích hợp
print("\n=== THONG TIN DU LIEU SAU TICH HOP ===")
print("Kich thuoc:", df.shape)
print("Bat dau:", df["datetime"].min())
print("Ket thuc:", df["datetime"].max())

print("\n=== KIEU DU LIEU ===")
print(df.dtypes)

print("\n=== GIA TRI THIEU ===")
print(df.isna().sum())

print("\n=== GIA TRI TRUNG LAP ===")
print("So dong trung:", df.duplicated().sum())
print("So moc thoi gian trung:", df["datetime"].duplicated().sum())

print("\n=== CHAT LUONG DU LIEU ===")
print("So tai dien quan sat goc:", (~df["was_imputed"]).sum())
print("So tai dien duoc dien:", df["was_imputed"].sum())

print("\n=== THONG KE MO TA ===")

variables = [
    "load",
    "temperature",
    "humidity",
    "wind_speed"
]

print(df[variables].describe().round(2))

print("\n=== 5 DONG DAU ===")
print(df.head().to_string(index=False))

print("\n=== 5 DONG CUOI ===")
print(df.tail().to_string(index=False))

# Kiểm tra chất lượng dữ liệu cuối cùng
import numpy as np

expected_columns = [
    "datetime",
    "load",
    "temperature",
    "humidity",
    "wind_speed",
    "was_imputed"
]

expected_time = pd.date_range(
    start="2012-01-01 00:00:00",
    end="2014-12-31 23:00:00",
    freq="h",
    tz="UTC"
)

checks = {
    "Cau truc cot":
        df.columns.tolist() == expected_columns,

    "So quan sat":
        len(df) == len(expected_time),

    "Khong co gia tri thieu":
        df.isna().sum().sum() == 0,

    "Khong trung moc thoi gian":
        df["datetime"].duplicated().sum() == 0,

    "Thu tu thoi gian":
        df["datetime"].is_monotonic_increasing,

    "Tan suat theo gio":
        df["datetime"].diff().dropna().eq(
            pd.Timedelta(hours=1)
        ).all(),

    "Mui gio UTC":
        str(df["datetime"].dt.tz) == "UTC",

    "Khoang thoi gian day du":
        pd.DatetimeIndex(df["datetime"]).equals(expected_time),

    "Tai dien duong":
        (df["load"] > 0).all(),

    "Do am hop le":
        df["humidity"].between(0, 100).all(),

    "Toc do gio hop le":
        (df["wind_speed"] >= 0).all(),

    "Gia tri so huu han":
        np.isfinite(df[variables].to_numpy()).all(),

    "Co danh dau gia tri dien hop le":
        pd.api.types.is_bool_dtype(df["was_imputed"])
        and df["was_imputed"].sum() == 6
}

# Hiển thị kết quả kiểm tra
print("\n=== KIEM TRA DU LIEU ===")

for name, result in checks.items():
    print(f"{name}: {'PASS' if result else 'FAIL'}")

# Dừng xử lý nếu dữ liệu không hợp lệ
if not all(checks.values()):
    raise ValueError("Kiem tra du lieu khong dat.")

# Đường dẫn lưu dữ liệu
output_file = (
    ROOT / "data" / "preprocessed"
    / "electricity_weather_hourly.csv"
)

output_file.parent.mkdir(parents=True, exist_ok=True)

# Xuất dữ liệu
df.to_csv(output_file, index=False)

print("\n=== XUAT DU LIEU ===")
print("Tep:", output_file.name)
print("So dong:", len(df))
print("So cot:", len(df.columns))
print("Trang thai: Xuat du lieu thanh cong")
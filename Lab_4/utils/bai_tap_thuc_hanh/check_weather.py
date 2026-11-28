import pandas as pd
from pathlib import Path

# Đường dẫn dữ liệu
ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT / "data" / "raw" / "weather.csv"

# Đọc dữ liệu
df = pd.read_csv(FILE)
df["datetime"] = pd.to_datetime(df["datetime"])

# 1. Thông tin tổng quan
print("=== THONG TIN DU LIEU ===")
print("Kich thuoc:", df.shape)
print("Bat dau:", df["datetime"].min())
print("Ket thuc:", df["datetime"].max())

# 2. Kiểm tra chất lượng dữ liệu
print("\n=== GIA TRI THIEU ===")
print(df.isna().sum())

print("\n=== GIA TRI TRUNG LAP ===")
print("So dong trung:", df.duplicated().sum())
print("So moc thoi gian trung:", df["datetime"].duplicated().sum())

# 3. Kiểm tra thứ tự và tần suất thời gian
df = df.sort_values("datetime")

print("\n=== TAN SUAT THOI GIAN ===")
print(df["datetime"].diff().value_counts())

expected_time = pd.date_range(
    start=df["datetime"].min(),
    end=df["datetime"].max(),
    freq="h"
)

missing_time = expected_time.difference(df["datetime"])

print("So moc du kien:", len(expected_time))
print("So moc bi thieu:", len(missing_time))

# 4. Thống kê mô tả
print("\n=== THONG KE MO TA ===")
print(df[["temperature", "humidity", "wind_speed"]].describe().round(2))

# 5. Kiểm tra giá trị không hợp lệ
print("\n=== GIA TRI KHONG HOP LE ===")

print(
    "Do am khong hop le:",
    ((df["humidity"] < 0) | (df["humidity"] > 100)).sum()
)

print(
    "Toc do gio am:",
    (df["wind_speed"] < 0).sum()
)
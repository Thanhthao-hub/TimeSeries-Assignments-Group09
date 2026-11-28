from pathlib import Path

import numpy as np
import pandas as pd


# Đường dẫn dữ liệu gốc trong project Lab_4
ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT / "data" / "raw" / "METR-LA.csv"


def main():
    if not FILE.is_file():
        raise FileNotFoundError("Khong tim thay METR-LA.csv.")

    # Đọc dữ liệu, cột đầu tiên là mốc thời gian
    df = pd.read_csv(FILE, index_col=0, parse_dates=True)
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.hasnans:
        raise ValueError("Cot thoi gian khong hop le.")
    if df.empty:
        raise ValueError("Du lieu rong.")

    raw = df.to_numpy(dtype=np.float32)

    # 1. Thông tin tổng quan
    print("=== THONG TIN DU LIEU METR-LA ===")
    print("So moc thoi gian:", len(df))
    print("So tram cam bien:", df.shape[1])
    print("Tong so gia tri:", raw.size)
    print("Bat dau:", df.index.min())
    print("Ket thuc:", df.index.max())

    # 2. Kiểm tra cấu trúc và tần suất thời gian
    expected_time = pd.date_range(
        start=df.index.min(), end=df.index.max(), freq="5min"
    )
    missing_time = expected_time.difference(df.index)
    duplicate_time = df.index.duplicated().sum()
    checks = {
        "Du 207 tram cam bien": df.shape[1] == 207,
        "Khong trung moc thoi gian": duplicate_time == 0,
        "Moc thoi gian tang dan": df.index.is_monotonic_increasing,
        "Tan suat 5 phut": len(df) > 1 and df.index.to_series().diff()
            .dropna().eq(pd.Timedelta(minutes=5)).all(),
        "Khong thieu moc thoi gian": len(missing_time) == 0,
    }

    print("\n=== KIEM TRA CAU TRUC ===")
    print("So moc thoi gian trung:", duplicate_time)
    print("So moc thoi gian thieu:", len(missing_time))
    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    # 3. Thống kê chất lượng theo quy ước trong Notebook
    observed = np.isfinite(raw) & (raw > 0)
    counts = {
        "NaN": np.isnan(raw).sum(),
        "Bang 0": (raw == 0).sum(),
        "Am": (raw < 0).sum(),
        "Vo cuc": np.isinf(raw).sum(),
        "Hop le": observed.sum(),
        "Khong hop le": (~observed).sum(),
    }

    print("\n=== CHAT LUONG DU LIEU ===")
    for name, count in counts.items():
        print(f"{name}: {count:,} ({count / raw.size * 100:.3f}%)")

    print("So moc toan bo tram bang 0:", (raw == 0).all(axis=1).sum())
    print("So moc khong co gia tri hop le:", (~observed).all(axis=1).sum())

    # 4. Thống kê tốc độ trên các giá trị hợp lệ
    valid = raw[observed]
    print("\n=== THONG KE TOC DO HOP LE ===")
    if valid.size:
        print(f"Nho nhat: {valid.min():.3f}")
        print(f"Trung binh: {valid.mean():.3f}")
        print(f"Lon nhat: {valid.max():.3f}")
    else:
        raise ValueError("Khong co gia tri toc do hop le.")

    # Giá trị 0 và các giá trị không hợp lệ được xử lý trong Notebook.
    # Script chỉ kiểm tra dữ liệu, không sửa hoặc xuất lại file CSV.
    print("\n=== KET QUA KIEM TRA ===")
    print(f"Dat {sum(checks.values())}/{len(checks)} dieu kien cau truc.")
    if not all(checks.values()):
        raise ValueError("Cau truc du lieu khong dat yeu cau.")
    print("Gia tri khong hop le se duoc xu ly trong Notebook.")
    print("Hoan thanh kiem tra du lieu METR-LA.")


if __name__ == "__main__":
    main()

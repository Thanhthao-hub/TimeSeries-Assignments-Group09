"""Lab 1 - Tiền xử lý và kiểm tra chất lượng dữ liệu AirPassengers.

Mã này lặp lại phần tính toán của notebook `lab1_description.ipynb` (Bài 1, 2, 4)
để số liệu trong terminal trùng với số liệu trong notebook và Report.md.

Đầu vào : data/raw/airline-passengers.csv
Đầu ra  : data/preprocessed/airline-passengers_clean.csv  (cột: Month, Passengers)
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, adfuller, pacf

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "airline-passengers.csv"
OUT = ROOT / "data" / "preprocessed" / "airline-passengers_clean.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 1. Đọc dữ liệu
df = pd.read_csv(RAW)
df["Month"] = pd.to_datetime(df["Month"])
df = df.set_index("Month")
df.index.freq = "MS"
y = df["Passengers"]

print("TỔNG QUAN BỘ DỮ LIỆU AirPassengers")
print("-" * 55)
print(f"Số quan sát       : {len(df):,}")
print(f"Thời gian         : {df.index.min():%m/%Y} - {df.index.max():%m/%Y}")
print(f"Mean / Std        : {y.mean():.2f} / {y.std():.2f}")
print(f"Min               : {y.min()} ({y.idxmin():%m/%Y})")
print(f"Max               : {y.max()} ({y.idxmax():%m/%Y})")

# ---------------------------------------------------------------- 2. Chất lượng dữ liệu
gap = len(pd.date_range(df.index.min(), df.index.max(), freq="MS")) - len(df)
print("\nKIỂM TRA CHẤT LƯỢNG")
print(f"Giá trị thiếu (NaN)      : {int(y.isna().sum())}")
print(f"Timestamp trùng          : {int(df.index.duplicated().sum())}")
print(f"Mốc tháng bị thiếu (gap) : {gap}")
print(f"Giá trị <= 0             : {int((y <= 0).sum())}")
print(f"Index tăng dần           : {df.index.is_monotonic_increasing}")

# Dữ liệu gốc đã sạch nên file preprocessed giữ nguyên giá trị (144 dòng).
df.to_csv(OUT)
print(f"Đã lưu {len(df)} dòng vào {OUT.relative_to(ROOT)}")

# ---------------------------------------------------------------- 3. Bài 4: giả lập missing
df_missing = df.copy()
df_missing.iloc[10:13, 0] = np.nan
mask = df_missing["Passengers"].isna()
ffill = df_missing.ffill()["Passengers"]
inter = df_missing.interpolate()["Passengers"]
sai_so = pd.DataFrame({
    "Forward-fill": (ffill[mask] - y[mask]).abs(),
    "Interpolation": (inter[mask] - y[mask]).abs(),
})
print("\nBÀI 4. GIẢ LẬP 3 THÁNG THIẾU:", [d.strftime("%Y-%m") for d in y.index[mask]])
print(sai_so)
print("MAE:", sai_so.mean().round(2).to_dict())

# Outlier: rolling z-score, z-score toàn cục, IQR (giá trị gốc và tốc độ tăng trưởng)
z_roll = (y - y.rolling(12).mean()) / y.rolling(12).std()
z_glob = (y - y.mean()) / y.std()
q1, q3 = y.quantile([0.25, 0.75])
iqr = q3 - q1
out_iqr = y[(y < q1 - 1.5 * iqr) | (y > q3 + 1.5 * iqr)]
growth = np.log(y).diff().dropna()
g1, g3 = growth.quantile([0.25, 0.75])
out_g_iqr = growth[(growth < g1 - 1.5 * (g3 - g1)) | (growth > g3 + 1.5 * (g3 - g1))]
out_g_z = growth[((growth - growth.mean()) / growth.std()).abs() > 3]
print("\nSỐ OUTLIER")
print(f"Rolling mean/std (|z|>3, cửa sổ 12) : {int((z_roll.abs() > 3).sum())}")
print(f"Z-score toàn cục (|z|>3)            : {int((z_glob.abs() > 3).sum())}")
print(f"IQR trên giá trị gốc [{q1 - 1.5 * iqr:.1f}, {q3 + 1.5 * iqr:.1f}] : {len(out_iqr)}")
print(f"IQR / Z-score trên tốc độ tăng trưởng: {len(out_g_iqr)} / {len(out_g_z)}")

# ---------------------------------------------------------------- 4. Bài 1: ACF/PACF, ADF
a, p = acf(y, nlags=40), pacf(y, nlags=40, method="ywm")
print("\nBÀI 1. ACF / PACF (PACF dùng method='ywm' như trong notebook)")
print(pd.DataFrame({"ACF": a, "PACF": p}).round(3).loc[[1, 2, 6, 8, 12, 13, 24, 36]])


def adf_p(s):
    return adfuller(s.dropna())[1]


print(f"\nADF p-value chuỗi gốc                : {adf_p(y):.4f}")
print(f"ADF p-value sai phân bậc 1           : {adf_p(y.diff()):.4f}")
print(f"ADF p-value sai phân 1 + mùa vụ 12   : {adf_p(y.diff().diff(12)):.6f}")

# ---------------------------------------------------------------- 5. Bài 2: white noise
np.random.seed(42)
wn = pd.Series(np.random.normal(0, 1, 1000))
wn_acf = acf(wn, nlags=40)
wn_vuot = [k for k in range(1, 41) if abs(wn_acf[k]) > 1.96 / np.sqrt(len(wn))]
ap_vuot = [k for k in range(1, 41) if abs(a[k]) > 1.96 / np.sqrt(len(y))]
lb_wn = acorr_ljungbox(wn, lags=[10], return_df=True)["lb_pvalue"].iloc[0]
lb_ap = acorr_ljungbox(y, lags=[10], return_df=True)["lb_pvalue"].iloc[0]
print(f"\nBÀI 2. White noise: {len(wn_vuot)}/40 lag vượt ngưỡng, Ljung-Box p = {lb_wn:.3f}")
print(f"       AirPassengers: {len(ap_vuot)}/40 lag vượt ngưỡng, Ljung-Box p = {lb_ap:.1e}")

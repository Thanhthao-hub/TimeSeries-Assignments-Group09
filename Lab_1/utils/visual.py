"""Lab 1 - Vẽ lại toàn bộ hình của notebook `lab1_description.ipynb`.

Đầu vào : data/preprocessed/airline-passengers_clean.csv
Đầu ra  : assets/figure/01_*.png ... 12_*.png (cùng tên với hình dùng trong Report.md)
Chạy sau `processed.py`.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "assets" / "figure"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})

df = pd.read_csv(ROOT / "data" / "preprocessed" / "airline-passengers_clean.csv", index_col="Month", parse_dates=True)
df.index.freq = "MS"
y = df["Passengers"]


def save(name):
    plt.savefig(FIG / name, bbox_inches="tight")
    plt.close("all")
    print("Đã lưu", name)


# 01. Line plot có chú thích Min / Max / Mean (Bài 1.1)
mean_v, min_v, max_v = y.mean(), y.min(), y.max()
min_d, max_d = y.idxmin(), y.idxmax()
fig, ax = plt.subplots(figsize=(14, 5.5))
ax.plot(y.index, y.values, color="steelblue", linewidth=1.8, marker="o", markersize=3, label="Số hành khách thực tế")
ax.axhline(mean_v, color="red", linestyle="--", linewidth=1.5, label=f"Mean = {mean_v:.2f}")
ax.axhline(min_v, color="green", linestyle=":", linewidth=1.3, label=f"Min = {min_v:.0f}")
ax.axhline(max_v, color="purple", linestyle=":", linewidth=1.3, label=f"Max = {max_v:.0f}")
ax.scatter(min_d, min_v, color="green", s=100, edgecolor="black", zorder=5)
ax.annotate(f"Min: {min_v:.0f}\n{min_d:%m/%Y}", xy=(min_d, min_v), xytext=(25, -35), textcoords="offset points",
            fontsize=9, color="green", fontweight="bold", arrowprops=dict(arrowstyle="->", color="green"))
ax.scatter(max_d, max_v, color="purple", s=100, edgecolor="black", zorder=5)
ax.annotate(f"Max: {max_v:.0f}\n{max_d:%m/%Y}", xy=(max_d, max_v), xytext=(-85, 25), textcoords="offset points",
            fontsize=9, color="purple", fontweight="bold", arrowprops=dict(arrowstyle="->", color="purple"))
ax.annotate(f"Mean = {mean_v:.2f}", xy=(y.index[-1], mean_v), xytext=(-90, 10), textcoords="offset points",
            fontsize=9, color="red", fontweight="bold")
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
plt.xticks(rotation=45, ha="right")
ax.set_title("Số hành khách hàng không theo tháng (1949–1960)", fontsize=13, fontweight="bold", pad=15)
ax.set_xlabel("Thời gian (tháng/năm)")
ax.set_ylabel("Số hành khách (nghìn người)")
ax.grid(alpha=0.25, linestyle="--")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
ax.margins(y=0.12)
plt.tight_layout()
save("01_line_plot.png")

# 02, 03. ACF, PACF 40 lag (Bài 1.2)
plot_acf(y, lags=40)
plt.title("Biểu đồ ACF - 40 lags")
save("02_acf.png")
plot_pacf(y, lags=40, method="ywm")
plt.title("Biểu đồ PACF - 40 lags")
save("03_pacf.png")

# 04, 05. White noise và so sánh (Bài 2)
np.random.seed(42)
white_noise = pd.Series(np.random.normal(0, 1, 1000))
fig, ax = plt.subplots(figsize=(11, 4))
plot_acf(white_noise, lags=40, ax=ax)
ax.set_title("ACF của White Noise (1000 điểm)")
ax.set_xlabel("Lag")
plt.tight_layout()
save("04_acf_white_noise.png")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
plot_acf(white_noise, lags=40, ax=axes[0])
axes[0].set_title("White Noise (1000 điểm)")
plot_acf(y, lags=40, ax=axes[1])
axes[1].set_title("AirPassengers (144 điểm)")
plt.tight_layout()
save("05_acf_wn_vs_airpassengers.png")

# 06, 07. STL và ACF của residual (Bài 3)
stl = STL(y, period=12, robust=True).fit()
fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
parts = [(y, "Dữ liệu gốc (Observed)", "steelblue"), (stl.trend, "Xu hướng (Trend)", "orange"),
         (stl.seasonal, "Mùa vụ (Seasonal)", "green"), (stl.resid, "Phần dư (Residual)", "purple")]
for i, (data, title, color) in enumerate(parts):
    ax = axes[i]
    ax.plot(data.index, data, color=color, linewidth=1.5)
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
    ax.set_ylabel("Nghìn người")
    ax.set_xlabel("Năm")
    ax.grid(alpha=0.25, linestyle="--")
    if i >= 2:
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(axis="x", labelbottom=True)
fig.suptitle("Phân rã chuỗi thời gian AirPassengers bằng STL", fontsize=14, fontweight="bold")
plt.tight_layout()
save("06_decomposition_stl.png")

fig, ax = plt.subplots(figsize=(11, 4))
plot_acf(stl.resid.dropna(), lags=40, ax=ax)
ax.set_title("ACF của Residual sau STL")
ax.set_xlabel("Lag")
plt.tight_layout()
save("07_acf_residual_stl.png")

# 08. Trước / sau khi xử lý missing (Bài 4)
df_missing = df.copy()
df_missing.iloc[10:13, 0] = np.nan
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(df_missing["Passengers"], marker="o", markersize=2, label="Trước xử lý (có NaN)")
ax.plot(df_missing.interpolate()["Passengers"], linewidth=1.3, label="Sau Interpolation")
ax.set_title("Toàn chuỗi: trước và sau xử lý missing")
ax.legend()
plt.tight_layout()
save("08_missing_before_after.png")

# 09, 10. Rolling mean / std (Bài 5.2)
rmean = y.rolling(window=12, min_periods=12).mean()
rstd = y.rolling(window=12, min_periods=12).std()
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(y.index, y, alpha=0.5, label="Dữ liệu gốc")
ax.plot(rmean.index, rmean, linewidth=2, label="Rolling mean 12 tháng")
ax.set_title("Rolling Mean – cửa sổ 12 tháng")
ax.set_xlabel("Thời gian")
ax.set_ylabel("Passengers")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
save("09_rolling_mean.png")
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(rstd.index, rstd, linewidth=1.8)
ax.set_title("Rolling Standard Deviation – cửa sổ 12 tháng")
ax.set_xlabel("Thời gian")
ax.set_ylabel("Rolling std")
ax.grid(alpha=0.3)
plt.tight_layout()
save("10_rolling_std.png")

# 11, 12. Seasonal plot và heatmap (Bài 5.3, 5.4)
sd = df.reset_index()
sd["Year"], sd["Month_num"] = sd["Month"].dt.year, sd["Month"].dt.month
table = sd.pivot(index="Month_num", columns="Year", values="Passengers")
labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
fig, ax = plt.subplots(figsize=(12, 6))
for year in table.columns:
    ax.plot(table.index, table[year], marker="o", linewidth=1.2, label=str(year))
ax.set_xticks(range(1, 13), labels)
ax.set_title("Seasonal Plot theo tháng")
ax.set_xlabel("Tháng")
ax.set_ylabel("Passengers")
ax.legend(title="Năm", bbox_to_anchor=(1.02, 1), loc="upper left", ncol=2)
ax.grid(alpha=0.3)
plt.tight_layout()
save("11_seasonal_plot.png")

fig, ax = plt.subplots(figsize=(11, 6))
im = ax.imshow(table.values, aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(table.shape[1]))
ax.set_xticklabels(table.columns, rotation=45)
ax.set_yticks(range(12))
ax.set_yticklabels(labels)
ax.grid(False)
for i in range(12):
    for j in range(table.shape[1]):
        v = table.values[i, j]
        ax.text(j, i, int(v), ha="center", va="center", fontsize=7.5, color="white" if v > 420 else "black")
fig.colorbar(im, ax=ax, label="Passengers")
ax.set_title("Heatmap seasonality: tháng × năm")
ax.set_xlabel("Năm")
ax.set_ylabel("Tháng")
plt.tight_layout()
save("12_heatmap_month_year.png")

"""Các hàm dùng chung cho toàn bộ Lab 3 (chuỗi thời gian + Machine Learning).

Quy ước thống nhất của nhóm:
- Làm sạch: gộp giờ trùng bằng trung bình, dựng lưới 1 giờ liên tục, giờ thiếu được
  ffill và đánh dấu `was_imputed` (không dùng giờ tự điền làm nhãn y).
- Feature: lag_1..lag_p và rolling mean/std (cửa sổ 3, 24, 168) tính trên shift(1)
  nên không chứa giá trị tại thời điểm cần dự báo (không rò rỉ tương lai).
- Chia train/test: 80% đầu / 20% cuối theo thời gian (không shuffle).
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "AEP_hourly.csv"
PROC_DIR = ROOT / "data" / "preprocessed"
FIG_DIR = ROOT / "assets" / "figure"
TAB_DIR = ROOT / "assets" / "tables"
for _d in (PROC_DIR, FIG_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

TARGET = "AEP_MW"
SEED = 42
P = 24                      # số lag mặc định (1 ngày)
WINDOWS = [3, 24, 168]      # cửa sổ rolling (giờ)
TEST_RATIO = 0.20
HORIZONS = [1, 3, 6, 12, 24]


# ----------------------------------------------------------------------------
# Bước 1. Chuẩn bị dữ liệu
# ----------------------------------------------------------------------------
def load_raw(path=RAW_PATH):
    df = pd.read_csv(path)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df[TARGET] = pd.to_numeric(df[TARGET])
    return df


def clean_series(raw):
    """Trả về DataFrame [Datetime, AEP_MW, was_imputed] trên lưới 1 giờ liên tục."""
    uniq = raw.sort_values("Datetime").groupby("Datetime", as_index=False)[TARGET].mean()
    idx = pd.date_range(uniq["Datetime"].min(), uniq["Datetime"].max(), freq="h")
    out = uniq.set_index("Datetime").reindex(idx)
    out.index.name = "Datetime"
    out["was_imputed"] = out[TARGET].isna()
    out[TARGET] = out[TARGET].ffill()
    return out.reset_index()


def load_clean():
    """Đọc chuỗi đã làm sạch (tạo lại nếu chưa có file)."""
    f = PROC_DIR / "AEP_hourly_clean.csv"
    if f.exists():
        return pd.read_csv(f, parse_dates=["Datetime"])
    df = clean_series(load_raw())
    df.to_csv(f, index=False)
    return df


# ----------------------------------------------------------------------------
# Bước 2. Lag features / rolling features
# ----------------------------------------------------------------------------
def add_lags(df, p, col=TARGET):
    lags = {f"lag_{i}": df[col].shift(i) for i in range(1, p + 1)}
    return pd.concat([df, pd.DataFrame(lags, index=df.index)], axis=1)


def add_rolling(df, windows=WINDOWS, col=TARGET):
    past = df[col].shift(1)
    new = {}
    for w in windows:
        new[f"rolling_mean_{w}"] = past.rolling(w).mean()
        new[f"rolling_std_{w}"] = past.rolling(w).std()
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def lag_cols(p):
    return [f"lag_{i}" for i in range(1, p + 1)]


def rolling_cols(windows=WINDOWS):
    return [f"rolling_{s}_{w}" for w in windows for s in ("mean", "std")]


def build_supervised(df_clean, p=P, windows=WINDOWS, warmup=max(WINDOWS)):
    """Bảng học có giám sát: bỏ `warmup` dòng đầu (chưa đủ quá khứ) và các dòng
    có y là giá trị tự điền. Dùng chung `warmup` để mọi bộ feature có cùng tập dòng,
    nhờ đó các thí nghiệm so sánh trên đúng cùng một tập train/test."""
    d = add_lags(df_clean, p)
    d = add_rolling(d, windows)
    d = d.iloc[warmup:]
    d = d.dropna(subset=lag_cols(p) + rolling_cols(windows))
    d = d.loc[~d["was_imputed"]].drop(columns="was_imputed").reset_index(drop=True)
    return d


# ----------------------------------------------------------------------------
# Bước 4. Chia train/test theo thời gian
# ----------------------------------------------------------------------------
def time_split(df, test_ratio=TEST_RATIO):
    cut = int(len(df) * (1 - test_ratio))
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


# ----------------------------------------------------------------------------
# Bước 6. Đánh giá
# ----------------------------------------------------------------------------
def evaluate(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE (%)": float(np.mean(np.abs(err / y_true)) * 100),
    }


def save_table(df, name, **kw):
    df.to_csv(TAB_DIR / name, encoding="utf-8-sig", **kw)


def save_fig(fig, name, dpi=150):
    fig.savefig(FIG_DIR / name, dpi=dpi, bbox_inches="tight")


# ----------------------------------------------------------------------------
# Mở rộng: đặc trưng lịch (thời điểm đích luôn biết trước nên không rò rỉ)
# ----------------------------------------------------------------------------
def calendar_features(target_time):
    """Đặc trưng lịch cho một Series thời điểm (datetime64)."""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    hol = USFederalHolidayCalendar().holidays(start="2004-01-01", end="2018-12-31")
    return pd.DataFrame({
        "hour": target_time.dt.hour,
        "dayofweek": target_time.dt.dayofweek,
        "month": target_time.dt.month,
        "is_weekend": (target_time.dt.dayofweek >= 5).astype(int),
        "is_holiday": target_time.dt.normalize().isin(hol).astype(int),
    })

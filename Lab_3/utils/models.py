"""Cấu hình mô hình dùng chung (đảm bảo mọi notebook so sánh công bằng)."""
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

import os
from .common import SEED

XGB_PARAMS = dict(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8,
                  colsample_bytree=0.8, random_state=SEED, n_jobs=1)
RF_PARAMS = dict(n_estimators=100, max_features=0.5, random_state=SEED, n_jobs=-1)


def make_models():
    """Ba mô hình học máy được so sánh trong toàn bộ bài lab."""
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(**RF_PARAMS),
        "XGBoost": XGBRegressor(**XGB_PARAMS),
    }


# Chế độ chạy thử nhanh để kiểm tra luồng notebook (KHÔNG dùng cho kết quả báo cáo)
if os.environ.get("LAB3_FAST") == "1":
    XGB_PARAMS = {**XGB_PARAMS, "n_estimators": 20}
    RF_PARAMS = {**RF_PARAMS, "n_estimators": 8}

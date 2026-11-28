# Lab 3 – Dự báo chuỗi thời gian bằng Machine Learning (XGBoost)

Bộ dữ liệu: **Hourly Energy Consumption (PJM)** – `AEP_hourly.csv`, biến dự báo `AEP_MW` (MW). Dự án hợp nhất công việc của ba thành viên thành một pipeline thống nhất.

**File chính:** [`Lab3_XGBoost_Bai_Hoan_Chinh.ipynb`](Lab3_XGBoost_Bai_Hoan_Chinh.ipynb) (4 phần: I chuẩn bị dữ liệu và EDA, II XGBoost cơ sở, III nâng cao, IV trả lời câu hỏi). **Đọc kết quả:** [`Report.md`](Report.md).

> Notebook chính được lưu chưa có output. Số liệu trong Report khớp với nhận xét của notebook và với các bảng `assets/tables/*.csv`, hình `assets/figure/*.png` do cùng mã nguồn sinh ra.

## Cấu trúc thư mục

```
Lab_3/
  assets/
    figure/        14 hình (01_*, 02_*, 03_*, 04_*) do notebook sinh ra
    tables/        bảng kết quả CSV
    archive_nhom/  bản làm riêng của 3 thành viên (lưu trữ, không dùng cho báo cáo)
  data/raw/        AEP_hourly.csv
  data/preprocessed/  AEP_hourly_clean.csv, pred_*.csv, AEP_feature_dictionary.csv, AEP_supervised_sample.csv
  models/
  utils/           common.py (làm sạch, lag/rolling, chia tập, lưu hình/bảng), models.py (cấu hình mô hình)
  Lab3_XGBoost_Bai_Hoan_Chinh.ipynb   file chính
  01_chuan_bi_du_lieu_va_EDA.ipynb    } bản nguồn trước khi hợp nhất
  02_xgboost_co_so.ipynb              } (đã có output; nội dung được
  03_bai_tap_nang_cao.ipynb           } gộp vào notebook chính)
  04_tra_loi_cau_hoi.ipynb            }
  README.md, Report.md, requirements.txt
```

## Cách chạy

```bash
pip install -r requirements.txt
jupyter notebook Lab3_XGBoost_Bai_Hoan_Chinh.ipynb      # mở ở thư mục Lab_3, chọn Run All
# hoặc: jupyter nbconvert --to notebook --execute --inplace Lab3_XGBoost_Bai_Hoan_Chinh.ipynb
```

Phần III lâu nhất (khoảng 30 phút trên máy 1 CPU). Phần IV dùng lại `data/preprocessed/pred_test_models.csv` nên phải chạy Phần III trước. Đặt `LAB3_FAST=1` chỉ để kiểm tra luồng (không dùng cho kết quả báo cáo).

## Quy ước thống nhất của nhóm
- **Làm sạch:** gộp giờ trùng bằng trung bình, dựng lưới 1 giờ liên tục, giờ thiếu `ffill` và gắn cờ `was_imputed`; không dùng giờ tự điền làm nhãn.
- **Feature:** `lag_1…lag_24`; rolling mean/std cửa sổ 3, 24, 168 giờ tính trên `shift(1)` (không rò rỉ tương lai).
- **Chia dữ liệu:** 80% đầu train (96.880 giờ) / 20% cuối test (24.221 giờ) theo thời gian, không xáo trộn; tune chỉ dùng train.
- **Chỉ số:** MAE, RMSE, MAPE; luôn so với Naive lag_1 và Naive lag_24. Seed `42`.

## Kết quả chính (tập test, 24.221 giờ)

| Mô hình | MAPE |
|---|---|
| XGBoost cơ sở (24 lag) | 0,985% |
| XGBoost đã tune (24 lag + rolling) | 0,911% |
| Random Forest đã tune (24 lag + rolling) | 0,933% |
| Linear Regression (24 lag + rolling) | 1,012% |
| Naive lag_1 / lag_24 | 2,808% / 6,249% |

Hạn chế quan trọng: một lần chia train/test, xu hướng giảm dài hạn của tải, thí nghiệm ARIMA/SARIMA giới hạn (336 giờ); xem mục 6 của báo cáo.

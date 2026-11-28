# Lab 2: Kiểm định ADF và mô hình ARIMA/SARIMA

## 1. Giới thiệu

Quy trình: **kiểm định tính dừng (ADF) → sai phân → ACF/PACF chọn bậc → fit mô hình → chẩn đoán phần dư → dự báo và đánh giá**. Báo cáo đầy đủ: [`Report.md`](Report.md).

- **Phần thực hành (`lab2_bai_tap_thuc_hanh.ipynb`, dataset1):** doanh số thuốc theo tháng (`a10`), 204 quan sát (07/1991 – 06/2008); ARIMA, sau đó SARIMA; đánh giá bằng MAE, RMSE, MAPE; chia 80% train / 20% test (163 / 41).
- **Phần nâng cao (`lab2_bai_tap_nang_cao.ipynb`, dataset2):** AirPassengers, 144 quan sát; SARIMA so với ARIMA; test = 12 tháng cuối (train 132 tháng), đánh giá bằng MAE, RMSE.

Dữ liệu chia theo thứ tự thời gian (không shuffle); tập test không dùng để chọn bậc mô hình.

**Kết quả chính (dataset1 – a10)**

| Nội dung            | Kết quả                                                                                      |
| ------------------- | -------------------------------------------------------------------------------------------- |
| Chất lượng dữ liệu  | 204 quan sát (07/1991 – 06/2008), không thiếu; min 2.81, max 29.67, trung bình 10.69         |
| Xu hướng và mùa vụ  | Trung bình trượt 12 tháng tăng 3.5 → 23.2 (gấp 6.6 lần); mùa vụ rõ: đỉnh tháng 1 (hệ số 1.33), đáy tháng 2 (0.78); độ lệch chuẩn trượt tăng 0.63 → 2.96 |
| ADF chuỗi gốc       | ADF statistic = 3.145, p = 1.0000 → **không dừng**                                            |
| ADF sau sai phân 1  | ADF statistic = -2.495, p = 0.117 → **chưa dừng** (p > 0.05)                                 |
| ADF sau sai phân 2  | ADF statistic = -10.292, p = 3.544e-18 ( ≈ 0) → dừng                                                        |
| Mô hình ban đầu     | ARIMA(1,1,1): AIC = 582.47, BIC = 591.73; phần dư chưa sạch (lag 12 p ≈ 0); MAE = 3.667, RMSE = 4.624, MAPE = 18.04% |
| Mô hình được chọn | **SARIMA(1,1,1)(0,1,1,12)** (hoặc (1,1,1)(1,1,1,12)): AIC = 246.10, BIC = 258.15 |
| Chẩn đoán phần dư SARIMA | Ljung-Box (lag 12) p = 0.3626 > 0.05 → phần dư **đạt chuẩn nhiễu trắng** |
| Đánh giá SARIMA (41 tháng) | **MAE = 1.481, RMSE = 1.929, MAPE = 8.57%** (giảm hơn một nửa sai số so với ARIMA) |


**Kết quả chính (dataset2 – AirPassengers)**

| Nội dung            | Kết quả                                                                                  |
| ------------------- | ---------------------------------------------------------------------------------------- |
| Chất lượng dữ liệu  | 144 quan sát, không thiếu; min 104, max 622, trung bình 280.30 (nghìn hành khách)        |
| Xu hướng và mùa vụ  | Xu hướng tăng rõ; mùa vụ chu kỳ 12 tháng, dạng nhân; đỉnh tháng 7–8, đáy tháng 11        |
| ADF chuỗi gốc       | ADF statistic = 0.8154, p-value = 0.9919 → không dừng                                                    |
| Sai phân            | d = 1, D = 1, s = 12 → chuỗi dao động quanh 0, biên độ ổn định hơn                       |
| ACF/PACF            | Chỉ lag 1 vượt ngưỡng ±0.180 (ACF = PACF = -0.243)                                       |
| Mô hình chọn        | SARIMA(0,1,1)(0,1,1,12); AIC 803.41, BIC 811.37                                              |
| Chẩn đoán phần dư   | Ljung-Box lag 12: p = 0.0955 > 0.05, chưa thấy tự tương quan còn lại                    |
| Đánh giá (12 tháng) | SARIMA: MAE 16.09, RMSE 20.93; ARIMA(1,1,1): MAE 66.24, RMSE 91.23                           |
| Kết luận            | SARIMA vượt trội ARIMA: ARIMA dự báo gần như đường phẳng, SARIMA bám sát đỉnh và đáy |



---

## 2. Cấu trúc thư mục

```
Lab_2/
  assets/figure/
    bai_tap_thuc_hanh/    15 hình (01–15), trích từ notebook thực hành
    bai_tap_nang_cao/     8 hình (01–08), trích từ notebook nâng cao
  data/raw/               dataset1_raw.csv (a10), dataset2_raw.csv (AirPassengers)
  data/preprocessed/      dataset1_diff.csv, airline_diff.csv
  models/
  utils/bai_tap_thuc_hanh/  processed_dataset1.py, visual.py
  utils/bai_tap_nang_cao/   processed.py, processed_dataset2.py, visual.py
  lab2_bai_tap_thuc_hanh.ipynb
  lab2_bai_tap_nang_cao.ipynb
  README.md
  Report.md
```

Luồng dữ liệu: `data/raw → utils/*/processed*.py → data/preprocessed → notebook / utils/*/visual.py → assets/figure → Report.md`

## 3. Dữ liệu

**Dataset 1: a10 (phần thực hành)**

| Thuộc tính | Giá trị |
| --- | --- |
| Ý nghĩa | Doanh số thuốc (`a10`) theo tháng |
| Số quan sát | 204 (07/1991 – 06/2008); min 2.81 (02/1992), max 29.67 (01/2008) |
| Cột | `date`, `value` (file preprocessed thêm `diff1`, `diff2`) |
| Nguồn | `https://raw.githubusercontent.com/selva86/datasets/master/a10.csv` |

**Dataset 2: AirPassengers (phần nâng cao)**

| Thuộc tính | Giá trị |
| --- | --- |
| Ý nghĩa | Số hành khách hàng không quốc tế mỗi tháng (nghìn người), 1949–1960 |
| Số quan sát | 144 |
| Cột | `Month`, `Passengers` (`date`, `value` trong `airline_diff.csv`) |
| Nguồn | `https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv` (cùng nội dung `Lab_1/data/raw/airline-passengers.csv`) |

## 4. Cài đặt

Python 3.9+; `pip install -r requirements.txt` ở thư mục gốc repo (cần `pandas numpy matplotlib statsmodels scipy`).

## 5. Cách chạy

Chạy từ thư mục `Lab_2`:

```bash
python utils/bai_tap_thuc_hanh/processed_dataset1.py   # → data/preprocessed/dataset1_diff.csv
python utils/bai_tap_thuc_hanh/visual.py               # → assets/figure/bai_tap_thuc_hanh/*.png
python utils/bai_tap_nang_cao/processed.py             # → data/preprocessed/airline_diff.csv
python utils/bai_tap_nang_cao/visual.py                # → assets/figure/bai_tap_nang_cao/*.png
```

Hai notebook chạy ở thư mục `Lab_2` (hoặc Colab) bằng *Run all*. Notebook nâng cao đọc dữ liệu trực tiếp từ URL GitHub nên cần Internet; bản sao cục bộ là `data/raw/dataset2_raw.csv`.

## 6. Ghi chú

- Hình trong `assets/figure/` được trích từ output của notebook; `visual.py` sinh lại hình tương đương (hình thực hành lưu ở 150 dpi).
- Chia train/test theo thứ tự thời gian, **không shuffle**.
- AirPassengers có mùa vụ dạng nhân; có thể lấy log trước khi fit (đề không yêu cầu, notebook không dùng).
- Ghi chú lệch số trong notebook thực hành đã được sửa: ACF lag 12 phần dư SARIMA là 0.0372 (theo output), không phải -0.094.

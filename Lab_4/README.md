# LAB 4 - DỰ BÁO CHUỖI THỜI GIAN ĐA BIẾN

## 1. Giới thiệu

Lab 4 nghiên cứu và triển khai các phương pháp dự báo chuỗi
thời gian đa biến trên hai bài toán:

- Bài tập thực hành: Dự báo tải điện dựa trên dữ liệu điện
  và thời tiết.
- Bài tập nâng cao: Dự báo tốc độ giao thông tại nhiều trạm
  cảm biến.

Các mô hình được đánh giá và so sánh bằng ba chỉ số:
MAE, RMSE và MAPE.

## 2. Mục tiêu

- Hiểu đặc điểm của dữ liệu chuỗi thời gian đa biến.
- Khám phá và phân tích mối quan hệ giữa các biến.
- Tiền xử lý và chuẩn hóa dữ liệu.
- Xây dựng các đặc trưng dự báo từ dữ liệu quá khứ.
- Triển khai các mô hình thống kê, Machine Learning
  và Deep Learning.
- Đánh giá và so sánh khả năng dự báo của các mô hình.

## 3. Nguồn dữ liệu

### 3.1. Bài tập thực hành

**Electricity Load Diagrams 2011-2014**

Bộ dữ liệu tải điện của 370 khách hàng tại Bồ Đào Nha,
được ghi nhận với tần suất 15 phút.

Nguồn:
https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014

**Dữ liệu thời tiết**

Dữ liệu thời tiết lịch sử tại Lisbon trong giai đoạn
2012-2014, được thu thập từ Open-Meteo.

Các biến sử dụng:

- Nhiệt độ (°C).
- Độ ẩm tương đối (%).
- Tốc độ gió (km/h).

Nguồn:
https://open-meteo.com/en/docs/historical-weather-api

Lisbon được sử dụng làm địa điểm đại diện cho dữ liệu
thời tiết, không phải vị trí đã xác minh của từng khách hàng.

Dữ liệu điện được tổng hợp theo giờ, xử lý thời điểm chuyển
giờ mùa hè (DST), đồng bộ múi giờ UTC và tích hợp với
dữ liệu thời tiết.

### 3.2. Bài tập nâng cao

**METR-LA**

Bộ dữ liệu tốc độ giao thông tại 207 trạm cảm biến,
được ghi nhận với tần suất 5 phút.

Bài toán sử dụng 13 mốc quan sát liên tiếp để dự báo
tốc độ giao thông tại ba chân trời:

- 15 phút.
- 30 phút.
- 60 phút.

Nguồn tham khảo:
https://github.com/liyaguang/DCRNN

Dữ liệu sử dụng được cung cấp dưới dạng METR-LA.csv.
Đơn vị tốc độ được trình bày theo quy ước của bộ
METR-LA chuẩn là dặm/giờ (mph). File CSV không chứa
metadata để xác minh độc lập nguồn tải và đơn vị.

## 4. Phương pháp thực hiện

### 4.1. Bài tập thực hành

- Kiểm tra và xử lý dữ liệu điện, thời tiết.
- Khám phá dữ liệu và phân tích tương quan.
- Kiểm tra giá trị thiếu, ngoại lệ và tính mùa vụ.
- Chia dữ liệu theo thời gian với tỷ lệ 70/15/15.
- Chuẩn hóa dữ liệu bằng StandardScaler.
- Tạo cửa sổ trễ 24 giờ.
- Xây dựng Rolling Features và Load Trend.
- Kiểm định tính dừng bằng ADF.
- Lựa chọn bậc trễ VAR bằng tiêu chí thông tin.
- Huấn luyện VAR, XGBoost và LSTM.
- Dự báo cuốn chiếu (Walk-forward Forecasting).
- Đánh giá và so sánh kết quả dự báo.

Các mô hình sử dụng:

| Mô hình | Phương pháp |
|---|---|
| VAR | Mô hình thống kê đa biến |
| XGBoost | Machine Learning |
| LSTM | Deep Learning |

Mô hình LSTM gồm hai lớp LSTM với 64 và 32 đơn vị ẩn,
sau đó là một lớp Dense có một đầu ra.

### 4.2. Bài tập nâng cao

- Kiểm tra cấu trúc và chất lượng dữ liệu METR-LA.
- Xử lý các giá trị không hợp lệ.
- Chia dữ liệu theo thứ tự thời gian.
- Chuẩn hóa dữ liệu theo từng trạm cảm biến.
- Tạo cửa sổ đầu vào và nhãn dự báo.
- Huấn luyện và đánh giá các mô hình.

Các mô hình sử dụng:

| Mô hình | Phương pháp |
|---|---|
| Persistence | Giữ nguyên giá trị tốc độ đầu vào đã xử lý tại mốc dự báo |
| Ridge | Hồi quy tuyến tính có điều chuẩn L2 |
| LSTM | Học các mối phụ thuộc theo thời gian |

Các nhãn không hợp lệ được loại khỏi quá trình tính
hàm mất mát và đánh giá.

## 5. Cấu trúc thư mục

```text
Lab_4/
  assets/figure/
    bai_tap_thuc_hanh/    7 hình (load_overview, seasonality, load_weather_correlation,
                          xgboost_learning_curve, lstm_learning_curve,
                          validation_forecasts, test_forecasts)
    bai_tap_nang_cao/     3 hình (lstm_learning_curve, rmse_comparison, traffic_forecast)
  data/raw/               weather.csv (có sẵn); cần tự tải thêm 2 file lớn, xem 5.1
  data/preprocessed/      electricity_weather_hourly.csv
  models/
  utils/bai_tap_thuc_hanh/  check_weather.py, process_electricity.py
  utils/bai_tap_nang_cao/   process_traffic.py
  lab4_thuc_hanh.ipynb
  lab4_nang_cao.ipynb
  README.md
  Report.md
  requirements.txt
```

### 5.1. Dữ liệu gốc cần tải thêm (không kèm trong gói)

| File đặt trong `data/raw/` | Dùng cho | Nguồn |
|---|---|---|
| `electricityloaddiagrams20112014.zip` (chứa `LD2011_2014.txt`) | `process_electricity.py` | UCI, dataset 321 |
| `METR-LA.csv` | `process_traffic.py`, `lab4_nang_cao.ipynb` | Bộ METR-LA (tham khảo DCRNN) |

Notebook thực hành chỉ cần `data/preprocessed/electricity_weather_hourly.csv` (đã có sẵn); notebook nâng cao cần `METR-LA.csv`.

### Chức năng các script

| Script | Chức năng |
|---|---|
| `utils/bai_tap_thuc_hanh/check_weather.py` | Kiểm tra chất lượng dữ liệu thời tiết |
| `utils/bai_tap_thuc_hanh/process_electricity.py` | Xử lý và tích hợp dữ liệu điện với thời tiết |
| `utils/bai_tap_nang_cao/process_traffic.py` | Kiểm tra cấu trúc và chất lượng dữ liệu METR-LA |

Phần huấn luyện, dự báo và đánh giá mô hình thực hiện trực tiếp trong các notebook; hình trong `assets/figure/` được lưu từ notebook.

## 6. Môi trường thực hiện

- Ngôn ngữ lập trình: Python.
- Phiên bản Python đã sử dụng: 3.11.9.
- Công cụ phát triển: Visual Studio Code.
- Môi trường thực thi: Jupyter Notebook.
- Thiết bị huấn luyện: CPU.

Các thư viện cần thiết được khai báo trong requirements.txt.

## 7. Hướng dẫn chạy chương trình

### 7.1. Cài đặt thư viện

Mở Terminal tại thư mục gốc Lab_4 và thực hiện:

```bash
python -m pip install -r requirements.txt
```

### 7.2. Chạy bài tập thực hành

Bước 1: Kiểm tra dữ liệu thời tiết.

```bash
python utils/bai_tap_thuc_hanh/check_weather.py
```

Bước 2: Xử lý và tích hợp dữ liệu điện với thời tiết.

```bash
python utils/bai_tap_thuc_hanh/process_electricity.py
```

Dữ liệu sau xử lý được lưu tại:

```text
data/preprocessed/electricity_weather_hourly.csv
```

Bước 3: Mở Notebook:

```text
lab4_thuc_hanh.ipynb
```

Chọn Python Kernel phù hợp và thực hiện Run All.

### 7.3. Chạy bài tập nâng cao

Bước 1: Kiểm tra dữ liệu METR-LA.

```bash
python utils/bai_tap_nang_cao/process_traffic.py
```

Bước 2: Mở Notebook:

```text
lab4_nang_cao.ipynb
```

Chọn Python Kernel phù hợp và thực hiện Run All.

Script process_traffic.py chỉ kiểm tra dữ liệu gốc.
Các bước tiền xử lý, chuẩn hóa, tạo cửa sổ và huấn luyện
được thực hiện trực tiếp trong Notebook.

## 8. Kết quả thực nghiệm

Các kết quả dưới đây được ghi nhận từ lần thực thi
Notebook đã hoàn thành.

### 8.1. Bài tập thực hành

Kết quả đánh giá trên 3.944 mẫu kiểm tra hợp lệ:

| Mô hình | MAE (kW) | RMSE (kW) | MAPE (%) |
|---|---:|---:|---:|
| VAR(24) | 6451.381 | 9100.399 | 3.002 |
| XGBoost | 4124.886 | 6012.502 | 1.847 |
| LSTM | 9565.476 | 12448.246 | 4.168 |

XGBoost đạt sai số thấp nhất trên cả ba chỉ số
trong phạm vi thực nghiệm.

### 8.2. Bài tập nâng cao

Kết quả đánh giá trên 5.129 mẫu dự báo tại 207 trạm,
chỉ tính sai số đối với các nhãn hợp lệ.

| Chân trời | Mô hình | MAE (mph) | RMSE (mph) | MAPE (%) |
|---|---|---:|---:|---:|
| 15 phút | Persistence | 3.455 | 6.339 | 8.427 |
| 15 phút | Ridge | 3.259 | 5.904 | 8.640 |
| 15 phút | LSTM | 3.809 | 6.284 | 10.332 |
| 30 phút | Persistence | 4.138 | 7.922 | 10.598 |
| 30 phút | Ridge | 4.020 | 7.298 | 11.365 |
| 30 phút | LSTM | 4.009 | 6.777 | 11.143 |
| 60 phút | Persistence | 5.268 | 10.140 | 14.121 |
| 60 phút | Ridge | 5.192 | 9.013 | 15.491 |
| 60 phút | LSTM | 4.423 | 7.596 | 12.602 |

Xét theo RMSE, Ridge đạt kết quả tốt nhất tại chân trời
15 phút, trong khi LSTM đạt kết quả tốt nhất tại chân trời
30 và 60 phút.

Persistence đạt MAPE thấp nhất tại chân trời 15 và 30 phút.
LSTM đạt sai số thấp nhất trên cả ba chỉ số tại chân trời
60 phút.

Kết quả cho thấy hiệu quả của mô hình phụ thuộc vào
đặc điểm dữ liệu, chân trời dự báo và chỉ số đánh giá.

Kết quả thực nghiệm có thể chênh lệch khi thay đổi phiên bản
thư viện hoặc môi trường huấn luyện.

## 9. Kết luận

Lab 4 đã triển khai các phương pháp dự báo chuỗi thời gian
đa biến trên hai bài toán tải điện và giao thông.

Quy trình thực hiện bao gồm kiểm tra dữ liệu, tiền xử lý,
xây dựng đặc trưng, huấn luyện, dự báo và đánh giá mô hình.

Kết quả thực nghiệm cho thấy mô hình có kiến trúc phức tạp
hơn không nhất thiết luôn đạt khả năng dự báo tốt hơn.
Việc lựa chọn mô hình cần dựa trên đặc điểm bài toán
và kết quả đánh giá thực tế.

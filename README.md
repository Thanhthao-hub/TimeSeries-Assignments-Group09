# UTH Time Series Assignments — Nhóm 09

Môn **Phân tích dữ liệu chuỗi thời gian và dự báo** (PhD. Nguyễn Thị Khánh Tiên).

| Lab | Nội dung | Notebook chính | Tài liệu |
| --- | --- | --- | --- |
| 1 | Khám phá chuỗi thời gian (ACF/PACF, white noise, STL, chất lượng dữ liệu) | `Lab_1/lab1_description.ipynb` | [README](Lab_1/README.md) · [Report](Lab_1/Report.md) |
| 2 | Kiểm định ADF, ARIMA/SARIMA | `Lab_2/lab2_bai_tap_thuc_hanh.ipynb`, `Lab_2/lab2_bai_tap_nang_cao.ipynb` | [README](Lab_2/README.md) · [Report](Lab_2/Report.md) |
| 3 | Dự báo bằng XGBoost (dữ liệu AEP hourly) | `Lab_3/Lab3_XGBoost_Bai_Hoan_Chinh.ipynb` | [README](Lab_3/README.md) · [Report](Lab_3/Report.md) |
| 4 | Dự báo đa biến (VAR/XGBoost/LSTM; Persistence/Ridge/LSTM) | `Lab_4/lab4_thuc_hanh.ipynb`, `Lab_4/lab4_nang_cao.ipynb` | [README](Lab_4/README.md) · [Report](Lab_4/Report.md) |

Mỗi lab đặt notebook, README và Report ở thư mục gốc của lab. Hình nằm trong `assets/figure/`, bảng kết quả (Lab 3) trong `assets/tables/`, dữ liệu trong `data/raw/` và `data/preprocessed/`, mã hỗ trợ trong `utils/`. Notebook là nguồn chuẩn: số liệu và hình trong Report/README lấy từ notebook.

## Cài đặt

```bash
pip install -r requirements.txt
```

Lab 4 cần thêm dữ liệu gốc lớn (`METR-LA.csv`, `electricityloaddiagrams20112014.zip`) không kèm trong repo; xem `Lab_4/README.md`.

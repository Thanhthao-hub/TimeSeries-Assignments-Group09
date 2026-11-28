# Lab 1: Khám phá đặc tính dữ liệu chuỗi thời gian (AirPassengers)

## 1. Giới thiệu

Notebook chính **`lab1_description.ipynb`** gồm 6 bài: (1) ACF/PACF, (2) White Noise, (3) phân rã STL, (4) chất lượng dữ liệu, (5) trực quan hóa, (6) báo cáo. Báo cáo đầy đủ nằm trong [`Report.md`](Report.md).

| Nội dung | Kết quả |
| --- | --- |
| Chất lượng dữ liệu | 144 quan sát, không thiếu, không trùng, không ngoại lai |
| Xu hướng | Trung bình năm 126,7 → 476,2 (gấp 3,76 lần) |
| Mùa vụ | Chu kỳ 12 tháng, dạng nhân; đỉnh tháng 7–8, đáy tháng 11 |
| Tự tương quan | ACF lag 1 = 0,948; lag 12 = 0,760; không phải white noise |
| Tính dừng (ADF) | Gốc p = 0,9919; dừng sau sai phân bậc 1 + sai phân mùa vụ 12 |
| Kết luận | **Dữ liệu phù hợp để dự báo** |

## 2. Cấu trúc thư mục

```
Lab_1/
  assets/figure/          12 hình 01–12 (trích từ notebook)
  data/raw/               airline-passengers.csv (không sửa)
  data/preprocessed/      airline-passengers_clean.csv (do processed.py sinh ra)
  models/
  utils/processed.py      tiền xử lý + in lại số liệu chính của notebook
  utils/visual.py         vẽ lại các hình vào assets/figure/
  lab1_description.ipynb  file chính
  README.md
  Report.md
```

Luồng dữ liệu: `data/raw → utils/processed.py → data/preprocessed → utils/visual.py → assets/figure → Report.md`

## 3. Dữ liệu

| Thuộc tính | Giá trị |
| --- | --- |
| Ý nghĩa | Số hành khách hàng không quốc tế mỗi tháng (nghìn người) |
| Số quan sát | 144 (01/1949 – 12/1960) |
| Cột | `Month`, `Passengers` |
| Nguồn | Bộ dữ liệu Box & Jenkins; bản CSV từ `jbrownlee/Datasets/airline-passengers.csv` |

## 4. Cài đặt và chạy

Python 3.9+; từ thư mục gốc của repo: `pip install -r requirements.txt` (hoặc `pip install pandas numpy matplotlib statsmodels`).

```bash
cd Lab_1
python utils/processed.py   # 1. kiểm tra, tiền xử lý, in số liệu
python utils/visual.py      # 2. sinh 12 hình vào assets/figure/
```

Mở `lab1_description.ipynb` trong Jupyter tại thư mục `Lab_1` (hoặc Google Colab, tải kèm file CSV) rồi chọn *Run all*.

## 5. Ghi chú

- Notebook đã chạy sẵn (có kết quả và hình); các ô `google.colab` chỉ dùng khi chạy trên Colab.
- Ô tổng hợp cuối notebook dùng `pacf` mặc định (lag 1/13 = 0,955 / −0,718), khác Bài 1 (`ywm`: 0,948 / −0,540); Report dùng số của Bài 1.
- Các đặc trưng rolling chỉ phục vụ mô tả. Khi xây mô hình dự báo cần tính lại sau khi chia train/test và dùng `shift(1)` để tránh rò rỉ dữ liệu.

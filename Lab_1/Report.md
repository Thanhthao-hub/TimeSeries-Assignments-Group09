# BÁO CÁO LAB 1

## Khám phá đặc tính dữ liệu chuỗi thời gian

### Bộ dữ liệu: AirPassengers (1949–1960)

|                      |                                             |
| -------------------- | ------------------------------------------- |
| **Môn học**          | Phân tích dữ liệu chuỗi thời gian và dự báo |
| **Giảng viên**       | PhD. Nguyễn Thị Khánh Tiên                  |
| **Sinh viên / Nhóm** | NHÓM 9                                      |


---

## Mục lục

1. [Tóm tắt kết quả](#1-tóm-tắt-kết-quả)
2. [Mô tả dữ liệu](#2-mô-tả-dữ-liệu)
3. [Bài 1. ACF/PACF và tính dừng](#3-bài-1-acfpacf-và-tính-dừng)
4. [Bài 2. Kiểm tra White Noise](#4-bài-2-kiểm-tra-white-noise)
5. [Bài 3. Phân rã chuỗi (STL)](#5-bài-3-phân-rã-chuỗi-stl)
6. [Bài 4. Chất lượng dữ liệu](#6-bài-4-chất-lượng-dữ-liệu)
7. [Bài 5. Trực quan hóa](#7-bài-5-trực-quan-hóa)
8. [Bài 6. Báo cáo tổng hợp và kết luận](#8-bài-6-báo-cáo-tổng-hợp-và-kết-luận)
9. [Hạn chế và hướng phát triển](#9-hạn-chế-và-hướng-phát-triển)
10. [Phụ lục](#10-phụ-lục)

Mọi số liệu trong báo cáo lấy từ kết quả chạy của `lab1_description.ipynb` (file chính của Lab 1) và có thể tái lập bằng `utils/processed.py`, `utils/visual.py`.

---

## 1. Tóm tắt kết quả

| Câu hỏi | Kết quả |
| --- | --- |
| Dữ liệu có sạch không? | **Có.** 144 quan sát, không thiếu, không trùng, không gap, không có outlier theo 5 phương pháp |
| Xu hướng? | **Tăng mạnh**: trung bình năm 126,7 (1949) → 476,2 (1960), gấp **3,76 lần**; Trend STL 122,6 → 500,7 |
| Mùa vụ? | **Chu kỳ 12 tháng**, đỉnh tháng 7 (TB 351,3) và tháng 8 (351,1), đáy tháng 11 (232,8); độ mạnh `F_S` = 0,975 |
| Dạng mùa vụ? | **Dạng nhân**: biên độ mùa vụ 48,5 (1949) → 250,9 (1960); rolling std ×5,67 |
| Tự tương quan? | **Rất mạnh**: ACF lag 1 = 0,948; lag 12 = 0,760 |
| Có phải white noise? | **Không**: Ljung-Box (lag 10) p ≈ 1,1×10⁻¹⁷⁷ |
| Tính dừng (ADF)? | Gốc p = 0,9919 (không dừng); sai phân 1: 0,0542 (chưa dừng); sai phân 1 + mùa vụ 12: ≈ 0 (dừng) |
| Phù hợp để dự báo? | **Có** (về mặt cấu trúc dữ liệu) |

---

## 2. Mô tả dữ liệu

| Thuộc tính | Giá trị |
| --- | --- |
| Tên bộ dữ liệu | AirPassengers (`data/raw/airline-passengers.csv`) |
| Ý nghĩa | Số hành khách hàng không quốc tế mỗi tháng (nghìn người) |
| Giai đoạn / số quan sát | 01/1949 – 12/1960 / 144 (12 năm × 12 tháng) |
| Loại chuỗi | Một biến, cách đều theo tháng |
| Min / Max | 104 (11/1949) / 622 (07/1960) |
| Trung bình / Độ lệch chuẩn | 280,30 / 119,97 |
| Q1 / Trung vị / Q3 | 180,0 / 265,5 / 360,5 |

Năm dòng đầu: 112, 118, 132, 129, 121 (01/1949 – 05/1949).

![Hình 1. Số hành khách hàng không theo tháng](assets/figure/01_line_plot.png)
*Hình 1. Chuỗi gốc kèm Mean, Min, Max.*

Độ lệch chuẩn (≈ 120) rất lớn so với trung bình (≈ 280): chuỗi **tăng rõ theo thời gian**, lặp lại một mẫu tăng-giảm mỗi năm và các sóng càng về sau càng cao. Đây mới là nhận xét bằng mắt; các bài sau kiểm chứng bằng số.

---

## 3. Bài 1. ACF/PACF và tính dừng

![Hình 2. ACF 40 lag](assets/figure/02_acf.png)
*Hình 2. ACF (40 lag).*

![Hình 3. PACF 40 lag](assets/figure/03_pacf.png)
*Hình 3. PACF (40 lag, `method="ywm"`).*

| Lag | 1 | 2 | 6 | 8 | 12 | 13 | 24 | 36 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ACF | 0,948 | 0,876 | 0,682 | 0,656 | 0,760 | 0,713 | 0,532 | 0,337 |
| PACF | 0,948 | −0,229 | 0,008 | 0,090 | −0,135 | −0,540 | 0,048 | 0,046 |

- ACF vượt vùng tin cậy 95% (dải Bartlett vẽ trên Hình 2) tại **lag 1 đến 14**.
- PACF vượt ngưỡng ±0,163 tại **lag 1, 2, 9, 10, 11, 13**.

**Câu 1. Có tự tương quan mạnh không?** Có, rất mạnh. ACF lag 1 = 0,948; ACF giảm rất chậm (lag 6: 0,682; lag 24: 0,532; lag 36: 0,337). Chuỗi ngẫu nhiên thì ACF phải về gần 0 ngay sau lag 0.

**Câu 2. Có xu hướng/mùa vụ không?**
- **Xu hướng: có.** ACF giảm chậm và dương ở nhiều lag liên tiếp.
- **Mùa vụ chu kỳ 12 tháng: có.** ACF gợn sóng: giảm xuống 0,656 ở lag 8 rồi tăng lại lên đỉnh 0,760 ở lag 12; mẫu lặp lại ở lag 24 và 36. PACF có que âm sâu ở lag 13 (−0,540).

**Câu 3. Lag quan trọng nhất?** Lag 1 (ACF = PACF = 0,948) rồi lag 12 (ACF = 0,760, đỉnh mùa vụ năm). PACF còn nổi ở lag 2 (−0,229) và lag 13 (−0,540).

**Kiểm định ADF (mức 5%)**

| Chuỗi | ADF p-value | Kết luận |
| --- | ---: | --- |
| Chuỗi gốc | 0,9919 | Chưa bác bỏ nghiệm đơn vị: chưa dừng |
| Sai phân bậc 1 | 0,0542 | Chưa đủ cơ sở bác bỏ ở mức 5% |
| Sai phân bậc 1 + sai phân mùa vụ 12 | ≈ 0,000000 | Bác bỏ: có bằng chứng mạnh về tính dừng |

> Lưu ý: ô tổng hợp cuối notebook (Bài 6) tính PACF bằng `pacf(y, nlags=40)` (phương pháp mặc định) nên in PACF lag 1/lag 13 = 0,955 / −0,718. Báo cáo này dùng số của Bài 1 (`method="ywm"`, khớp với Hình 3): 0,948 / −0,540.

---

## 4. Bài 2. Kiểm tra White Noise

Sinh 1000 điểm `N(0, 1)` bằng NumPy (`seed = 42`): trung bình 0,0193; độ lệch chuẩn 0,9792.

![Hình 4. ACF của white noise](assets/figure/04_acf_white_noise.png)
*Hình 4. ACF của white noise (1000 điểm).*

![Hình 5. So sánh ACF](assets/figure/05_acf_wn_vs_airpassengers.png)
*Hình 5. ACF của white noise (trái) và AirPassengers (phải).*

| | White Noise | AirPassengers |
| --- | --- | --- |
| Số điểm | 1000 | 144 |
| Ngưỡng 95% (±1,96/√n) | 0,062 | 0,163 |
| ACF lag 1 | −0,007 | 0,948 |
| ACF lag 12 | 0,014 | 0,760 |
| Số lag vượt ngưỡng | 1/40 | 40/40 |
| Ljung-Box p (lag 10) | 0,657 | 1,1×10⁻¹⁷⁷ |

White noise chỉ có 1/40 lag vượt ngưỡng (lag 20, ACF = −0,0639, vượt rất nhẹ). Ở mức 95%, 40 lag kỳ vọng khoảng 2 lag vượt do ngẫu nhiên nên điều này bình thường. Ljung-Box p = 0,657 (lag 10) và 0,768 (lag 20) đều > 0,05: không bác bỏ H₀, đây là white noise.

**Năm dòng mô tả sự khác nhau**
1. **Độ lớn ACF:** white noise gần 0 ở mọi lag (lag 1 = −0,007); AirPassengers rất lớn (lag 1 = 0,948).
2. **Hình dạng:** white noise là các que ngắn ngẫu nhiên; AirPassengers giảm chậm (xu hướng) và gợn sóng với đỉnh ở lag 12, 24, 36 (mùa vụ).
3. **Ngưỡng 95%:** white noise 39/40 lag nằm trong ±0,062; AirPassengers 40/40 lag vượt ±0,163.
4. **Ljung-Box (lag 10):** 0,657 so với ≈ 10⁻¹⁷⁷.
5. **Khả năng dự báo:** white noise không dự báo được (tốt nhất là giá trị trung bình); AirPassengers có xu hướng và mùa vụ nên có cơ sở xây mô hình dự báo.

Hai ngưỡng khác nhau vì công thức phụ thuộc số điểm n: càng nhiều dữ liệu, ngưỡng càng nhỏ.

---

## 5. Bài 3. Phân rã chuỗi (STL)

STL với `period = 12`, `robust = True`.

![Hình 6. Phân rã STL](assets/figure/06_decomposition_stl.png)
*Hình 6. Observed, Trend, Seasonal, Residual.*

| Chỉ số | Giá trị |
| --- | --- |
| Trend | 122,6 (đầu) → 500,7 (cuối), tăng 378,2 |
| Mùa vụ | Cao nhất tháng 7 (+71,1); thấp nhất tháng 11 (−59,7) |
| Biên độ mùa vụ năm đầu / cuối | 48,5 / 250,9 (gấp ≈ 5,2 lần) |
| Độ mạnh xu hướng `F_T` / mùa vụ `F_S` | 0,996 / 0,975 |
| Residual | TB 0,27; Std 6,92; từ −26,5 đến 28,2 |
| Std residual 1949–1951 / 1958–1960 | 4,27 / 9,55 |

![Hình 7. ACF của residual](assets/figure/07_acf_residual_stl.png)
*Hình 7. ACF của residual sau STL.*

Ljung-Box trên residual: p = 0,000239 (lag 12) và 0,003038 (lag 24).

- **Xu hướng:** tăng, rất rõ và mượt.
- **Mùa vụ:** mạnh, chu kỳ 12 tháng, biên độ tăng dần theo thời gian (dạng nhân).
- **Residual có giống white noise không?** Chưa hoàn toàn: dao động quanh 0 nhưng Ljung-Box p < 0,05 ở cả hai lag (còn tự tương quan) và độ lệch chuẩn tăng theo mức chuỗi.

---

## 6. Bài 4. Chất lượng dữ liệu

**Dữ liệu gốc:** không thiếu, không trùng timestamp, không gap, không giá trị ≤ 0, index tăng dần.

**Giả lập missing:** xóa 3 tháng liên tiếp (11/1949, 12/1949, 01/1950; thật là 104, 118, 115).

| Tháng | Thật | Forward-fill | Interpolation |
| --- | ---: | ---: | ---: |
| 11/1949 | 104 | 119 (sai 15,0) | 120,75 (sai 16,75) |
| 12/1949 | 118 | 119 (sai 1,0) | 122,50 (sai 4,50) |
| 01/1950 | 115 | 119 (sai 4,0) | 124,25 (sai 9,25) |
| **MAE** | | **6,67** | **10,17** |

Forward-fill tạo đoạn phẳng, Interpolation tạo đoạn nối thẳng mượt hơn; cả hai không biết mùa vụ nên đều bỏ lỡ đáy tháng 11. Trên đúng 3 điểm này forward-fill sai ít hơn, nhưng đây là một trường hợp nhỏ nên không kết luận forward-fill tốt hơn nói chung.

![Hình 8. Trước và sau xử lý missing](assets/figure/08_missing_before_after.png)
*Hình 8. Đường "trước xử lý" bị đứt 11/1949 – 01/1950, đường "sau Interpolation" liền lại.*

**Outlier**

| Phương pháp | Số outlier |
| --- | ---: |
| Rolling mean/std (|z| > 3, cửa sổ 12) | 0 |
| Z-score toàn cục (|z| > 3) | 0 |
| IQR trên giá trị gốc (ngưỡng [−90,8; 631,2]) | 0 |
| IQR trên tốc độ tăng trưởng (log-diff) | 0 |
| Z-score trên tốc độ tăng trưởng | 0 |

Điểm "bất thường" nhất theo rolling z-score là 07/1955 nhưng chỉ đạt |z| = 2,27. Giá trị lớn nhất 622 nằm sát ngưỡng IQR trên (631,2) vì chuỗi đi lên, không phải vì bất thường; với chuỗi có xu hướng nên dùng rolling hoặc tốc độ tăng trưởng thay vì IQR/z-score trực tiếp.

---

## 7. Bài 5. Trực quan hóa

![Hình 9. Rolling mean](assets/figure/09_rolling_mean.png)
*Hình 9. Rolling mean 12 tháng.*

![Hình 10. Rolling std](assets/figure/10_rolling_std.png)
*Hình 10. Rolling std 12 tháng.*

| Chỉ số | Đầu | Cuối | Gấp |
| --- | ---: | ---: | ---: |
| Rolling mean 12 | 126,7 | 476,2 | 3,76 lần |
| Rolling std 12 | 13,7 | 77,7 | 5,67 lần |

![Hình 11. Seasonal plot](assets/figure/11_seasonal_plot.png)
*Hình 11. Seasonal plot theo tháng.*

![Hình 12. Heatmap tháng × năm](assets/figure/12_heatmap_month_year.png)
*Hình 12. Heatmap seasonality (ô đậm nhất T7/1960 = 622; nhạt nhất T11/1949 = 104).*

| Năm | 1949 | 1950 | 1951 | 1952 | 1953 | 1954 | 1955 | 1956 | 1957 | 1958 | 1959 | 1960 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Trung bình | 126,7 | 139,7 | 170,2 | 197,0 | 225,0 | 238,9 | 284,0 | 328,2 | 368,4 | 381,0 | 428,3 | 476,2 |
| Biên độ (max − min) | 44 | 56 | 54 | 71 | 92 | 114 | 131 | 142 | 166 | 195 | 217 | 232 |

Trung bình theo tháng: cao nhất Jul 351,3 và Aug 351,1; thấp nhất Nov 232,8 và Feb 235,0.

**Kết luận**
1. **Xu hướng:** tăng mạnh và liên tục (×3,76).
2. **Mùa vụ:** chu kỳ 12 tháng, đỉnh giữa năm; hình dạng ổn định nhưng biên độ tăng dần theo mức chuỗi.
3. **Bất thường:** không có. Min 104 và Max 622 là hai cực của mùa vụ; mức giảm lớn nhất tháng-sau-tháng −20,0% (09/1958: 505 → 404) và mức tăng lớn nhất +25,0% (03/1954: 188 → 235) đều thuộc quy luật mùa vụ.

---

## 8. Bài 6. Báo cáo tổng hợp và kết luận

| Chỉ tiêu | Kết quả |
| --- | --- |
| Số quan sát / khoảng thời gian | 144 / 01/1949 – 12/1960 |
| Giá trị thiếu | 0 |
| Min / Max / Trung bình | 104 / 622 / 280,3 |
| ACF lag 1 / lag 12 | 0,948 / 0,760 |
| ADF p: gốc / sai phân 1 / sai phân 1 + mùa vụ 12 | 0,9919 / 0,0542 / ≈ 0 |
| White noise: lag vượt ngưỡng / Ljung-Box p | 1/40 / 0,657 |
| AirPassengers: lag vượt ngưỡng / Ljung-Box p | 40/40 / 1,1×10⁻¹⁷⁷ |
| STL `F_S` (chuỗi gốc / log) | 0,975 / 0,959 |
| STL Ljung-Box p residual (lag 12 / lag 24) | 0,00024 / 0,00304 |
| Outlier (IQR / rolling / z-score tăng trưởng) | 0 / 0 / 0 |
| Trung bình năm đầu → cuối | 127 → 476 (gấp 3,76) |
| Tháng cao nhất / thấp nhất (trung bình) | Jul (351) / Nov (233) |

**Kết luận: dữ liệu phù hợp để xây dựng mô hình dự báo**, vì:
- Tự tương quan mạnh và không phải white noise.
- Có xu hướng tăng dài hạn và mùa vụ 12 tháng ổn định (ACF, STL, seasonal plot, heatmap đồng thuận).
- Dữ liệu sạch: không thiếu, không ngoại lai.

**Lưu ý trước khi mô hình hóa**
- Chuỗi gốc không dừng (ADF p = 0,9919) → cần sai phân bậc 1 và sai phân mùa vụ 12 (hoặc mô hình xử lý sẵn).
- Phương sai tăng theo mức (rolling std ×5,67, biên độ mùa vụ tăng) → nên dùng log hoặc mô hình mùa vụ dạng nhân.
- Residual sau STL còn tự tương quan → còn thông tin để mô hình khai thác.

**Hướng mô hình hóa tiếp theo:** baseline (naive, seasonal naive) → Holt-Winters dạng nhân → SARIMA trên chuỗi log; chia train/test **theo thời gian** và đánh giá bằng MAE, RMSE, MAPE, MASE. (Lab 2 đã thực hiện SARIMA trên chính chuỗi này.)

---

## 9. Hạn chế và hướng phát triển

**Hạn chế**
1. Chỉ một chuỗi, 144 điểm, dữ liệu lịch sử (1949–1960); ACF ở lag lớn kém chắc chắn.
2. Chưa xây dựng mô hình dự báo nên kết luận "phù hợp để dự báo" dựa trên cấu trúc dữ liệu, chưa dựa trên sai số dự báo.
3. ADF sau sai phân + mùa vụ được kiểm trên chuỗi gốc (không log); chuỗi log chưa được kiểm định ADF riêng.
4. Dạng nhân được nhận định từ biên độ/rolling std (bằng chứng gợi ý), chưa so sánh định lượng mô hình cộng và nhân.
5. Hai cách đếm "lag vượt ngưỡng" khác nhau: dải Bartlett trên hình ACF (14 lag) và ngưỡng ±1,96/√n trong Bài 2 (40/40 lag).

**Hướng phát triển:** chia train/test theo thời gian và backtesting; so sánh ETS, SARIMA, Prophet, mô hình học máy với lag/rolling; STL trên chuỗi log; khoảng dự báo.

---

## 10. Phụ lục

### 10.1. Cấu trúc thư mục

```
Lab_1/
├── assets/figure/            # 12 hình (01–12) trích từ lab1_description.ipynb
├── data/
│   ├── raw/airline-passengers.csv
│   └── preprocessed/airline-passengers_clean.csv
├── utils/
│   ├── processed.py          # tiền xử lý, kiểm tra chất lượng, in lại số liệu của notebook
│   └── visual.py             # vẽ lại 12 hình vào assets/figure/
├── models/
├── lab1_description.ipynb    # file chính
├── README.md
└── Report.md
```

### 10.2. Tài liệu tham khảo
1. Slide môn học *Phân tích dữ liệu chuỗi thời gian và dự báo*, Chương 1–2 (PhD. Nguyễn Thị Khánh Tiên).
2. Tài liệu `statsmodels`: `plot_acf`, `plot_pacf`, `STL`, `adfuller`, `acorr_ljungbox`.

# Báo cáo Bài thực hành 3 – Dự đoán chuỗi thời gian bằng Machine Learning

**Dữ liệu:** Hourly Energy Consumption (PJM), file `AEP_hourly.csv` · **Biến dự báo:** `AEP_MW` (MW) · **Mô hình chính:** XGBoost Regressor
**Mã nguồn và kết quả:** xem `README.md`; mọi con số trong báo cáo khớp với nhận xét của notebook chính **`Lab3_XGBoost_Bai_Hoan_Chinh.ipynb`** và với các bảng trong `assets/tables/` (hình trong `assets/figure/`). Bốn notebook `01`–`04` là bản nguồn trước khi hợp nhất.

---

## 0. Tóm tắt kết quả

| Nội dung | Kết quả chính |
|---|---|
| Mô hình cơ sở (XGBoost, 24 lag) | MAE **142,8 MW**, RMSE 194,1 MW, MAPE **0,985%**; giảm MAPE 64,9% so với Naive lag_1 và 84,2% so với Naive lag_24 |
| Lag quan trọng nhất | `lag_1` áp đảo; chu kỳ ngày (`lag_22–24`) là nguồn thông tin thứ hai (xem phần 2.7) |
| Rolling mean/std | Cải thiện nhẹ, rõ nhất ở XGBoost (−3,1% MAPE) |
| Multi-step | Sai số tăng từ 0,98% (h=1) lên 6,07% (h=24); **Direct tốt hơn Recursive** với mô hình cây; ở h=24 chỉ ngang mốc "cùng giờ hôm qua" |
| Tune bằng `TimeSeriesSplit` | XGBoost: MAPE 0,955% → **0,911%** (tốt hơn mặc định ở cả 5 fold); Random Forest: không đổi có ý nghĩa |
| Xếp hạng (30 feature) | XGBoost đã tune 0,911% < RF 0,933% < XGBoost mặc định 0,955% < Linear Regression 1,012% |
| Mở rộng: đặc trưng lịch | Giảm MAPE h=24 từ 6,07% xuống 5,06% |

**Ba kết luận cần nhớ:**
1. XGBoost tốt nhất trong các mô hình thử, nhưng **chỉ hơn Linear Regression khoảng 10%** và chỉ vượt Random Forest sau khi tune.
2. Tăng số lag giúp mạnh nhất đến p = 24; sau đó **Linear Regression tiếp tục tốt lên còn XGBoost bão hòa**, nên từ p ≥ 48 Linear Regression thắng.
3. Ở dự báo một bước ngắn hạn, **SARIMA ngang XGBoost** trên đoạn thử nghiệm; ưu thế của XGBoost nằm ở khả năng dùng thêm biến giải thích (lịch, ngày lễ), dự báo nhiều bước kiểu Direct và mở rộng quy mô.

---

## 1. Dữ liệu và chuẩn bị (Bước 1)

- File gốc 121.273 dòng, không thiếu `AEP_MW`, có **4 thời điểm bị lặp** (đêm chuyển giờ mùa hè). Trên lưới 1 giờ liên tục (121.296 giờ) có **27 giờ (0,022%) phải điền**; 24/27 rơi đúng đêm DST, 3 giờ còn lại là mất số liệu thật (2010-12-10 00:00, 2012-12-06 04:00, 2014-03-11 14:00).
- **Cách xử lý thống nhất:** gộp giờ trùng bằng trung bình; điền giờ thiếu bằng `ffill` và gắn cờ `was_imputed`; **không dùng giờ tự điền làm nhãn `y`**.
- Sau khi bỏ 168 dòng đầu (chưa đủ quá khứ cho rolling 168 giờ) và các giờ có nhãn tự điền: **121.101 quan sát** (2004-10-08 → 2018-08-03).

**Đặc điểm chuỗi (EDA):**
![Hình 1. Toàn bộ chuỗi và xu hướng dài hạn](assets/figure/01_toan_bo_chuoi.png)
*Hình 1. Toàn bộ chuỗi và xu hướng dài hạn*

- Có **xu hướng giảm**: trung bình năm từ 16.645 MW (2007) xuống 14.484 MW (2017).
![Hình 2. Chu kỳ theo giờ, thứ và tháng](assets/figure/01_chu_ky_gio_thu_thang.png)
*Hình 2. Chu kỳ theo giờ, thứ và tháng*

- Chu kỳ ngày (thấp nhất 3–5 giờ sáng, cao nhất buổi tối), cuối tuần thấp hơn, hai đỉnh mùa (đông và hè).
- ACF: 0,976 (lag 1), 0,291 (lag 12), **0,874 (lag 24)**, 0,739 (lag 48), **0,759 (lag 168)** → có chu kỳ ngày và chu kỳ tuần.
![Hình 3. ACF và PACF](assets/figure/01_acf_pacf.png)
*Hình 3. ACF và PACF*


## 2. Mô hình cơ sở (Bước 2–7)

### 2.1 Lag features (Bước 2) và chia X–y (Bước 3)
`lag_k = AEP_MW(t−k)`, k = 1…24. Đã kiểm tra tự động không rò rỉ tương lai (lag đúng giờ, rolling không chứa `y` tại t).

### 2.2 Chia train/test theo thời gian (Bước 4)
80% đầu làm train (96.880 dòng, đến 2015-10-28 16:00), 20% cuối làm test (24.221 dòng, đến 2018-08-03). Không xáo trộn. Trung bình tải ở test (14.717 MW) thấp hơn train (15.698 MW).
![Hình 4. Ranh giới train/test](assets/figure/02_chia_train_test.png)
*Hình 4. Ranh giới train/test*


### 2.3 Huấn luyện (Bước 5)
XGBoost: 500 cây, `learning_rate=0,05`, `max_depth=6`, `subsample=0,8`, `colsample_bytree=0,8`, `random_state=42`.

### 2.4 Đánh giá (Bước 6)
| Mô hình | MAE | RMSE | MAPE (%) |
|---|---|---|---|
| Naive (lag_1) | 407,74 | 525,67 | 2,81 |
| Naive (lag_24) | 921,81 | 1221,64 | 6,25 |
| XGBoost (24 lag) | 142,78 | 194,14 | 0,985 |

![Hình 5. Thực tế và dự báo – 7 ngày cuối tập test](assets/figure/02_actual_vs_pred_7ngay.png)
*Hình 5. Thực tế và dự báo – 7 ngày cuối tập test*


### 2.5 Phân tích sai số
- Sai số gần đối xứng quanh 0 (trung bình −10 MW); |sai số| trung vị 110 MW, P90 304 MW, P99 599 MW; lớn nhất 3.654 MW.
- **Yếu nhất ở giờ chuyển pha:** giờ 7 (MAPE 1,61%), giờ 21 (1,34%), giờ 6 (1,27%); tốt nhất buổi chiều (giờ 17: 0,68%).
- Cuối tuần kém hơn ngày thường (1,07% so với 0,95%); mùa hè tốt nhất (0,86%), mùa thu kém nhất (1,08%).
- Dự báo **không bị trễ hệ thống** (độ lệch khớp nhất k = 0).
![Hình 5b. Phân tích phần dư](assets/figure/02_phan_tich_sai_so.png)
*Hình 5b. Phân phối và phần dư của sai số dự báo*

![Hình 6. Sai số theo giờ và theo mùa](assets/figure/02_sai_so_theo_gio_mua.png)
*Hình 6. Sai số theo giờ và theo mùa*


### 2.6 Feature importance (Bước 7)
![Hình 7. Gain importance và permutation importance](assets/figure/02_feature_importance.png)
*Hình 7. Gain importance và permutation importance*


| Lag | Gain | Hạng gain | Permutation (tăng MAE, MW) | Hạng permutation |
|---|---|---|---|---|
| lag_1 | 0,496 | 1 | 2.653 | 1 |
| lag_24 | 0,011 | 6 | 301 | 2 |
| lag_2 | 0,322 | 2 | 222 | 3 |
| lag_23 | 0,043 | 4 | 220 | 4 |
| lag_22 | 0,047 | 3 | 106 | 5 |

### 2.7 Kết luận Bước 7
`lag_1` chi phối (xáo cột này làm MAE tăng 2.653 MW); top-2 lag chiếm 81,8% tổng gain. **Hai thước đo không đồng ý:** `lag_24` chỉ hạng 6 theo gain nhưng hạng 2 theo permutation, vì gain bị chia nhỏ cho các lag 22–24 tương quan cao. Nhóm chu kỳ ngày (lag 22–24) có permutation 628 MW, lớn hơn nhóm lag 2–3 (310 MW) và lag 4–21 (164 MW). **Không nên chỉ dựa vào gain.**

---

## 3. Bài tập nâng cao

### 3.1 Rolling mean / rolling std
Thêm 6 feature (trung bình và độ lệch chuẩn cửa sổ 3, 24, 168 giờ, tính trên `shift(1)`):

| MAPE (%) | 24 lag | 24 lag + rolling |
|---|---|---|
| Linear Regression | 1,018 | 1,012 |
| Random Forest | 0,941 | 0,934 |
| XGBoost | 0,985 | 0,955 |

Cải thiện nhỏ (LR −0,6%, RF −0,7%, **XGBoost −3,1%**). Trong XGBoost, 6 rolling features chiếm 27,6% gain, `rolling_mean_3` đứng hạng 2. Giải thích hợp lý: trung bình 3 giờ là tổ hợp tuyến tính của 3 lag đầu nên mô hình tuyến tính tự tạo được, còn cây thì không (giả thuyết, chưa kiểm chứng riêng).

### 3.2 Dự báo multi-step (MAPE %, horizon tính bằng giờ)
Hai chiến lược: **Direct** (mỗi horizon một mô hình) và **Recursive** (một mô hình 1 bước, đưa dự báo làm lag). Train dừng sớm hơn test 24 giờ để nhãn không chồng lấn.

| Chiến lược | Mô hình | h = 1 | h = 3 | h = 6 | h = 12 | h = 24 |
|---|---|---|---|---|---|---|
| Direct | Linear Regression | 1,02 | 2,37 | 3,91 | 5,52 | 6,44 |
| Direct | Random Forest | 0,94 | 2,28 | 3,57 | 4,89 | 6,00 |
| Direct | XGBoost | 0,98 | 2,25 | 3,53 | 4,97 | 6,07 |
| Naive | Persistence (lag_1) | 2,81 | 7,87 | 13,43 | 16,15 | 6,25 |
| Naive | Seasonal (cùng giờ hôm qua) | 6,25 | 6,25 | 6,25 | 6,25 | 6,25 |
| Recursive | Linear Regression | 1,02 | 2,49 | 4,01 | 5,54 | 6,39 |
| Recursive | Random Forest | 0,94 | 2,37 | 3,98 | 5,44 | 6,37 |
| Recursive | XGBoost | 0,98 | 2,39 | 3,94 | 5,42 | 6,35 |

![Hình 8. MAPE theo horizon và chênh lệch Recursive − Direct](assets/figure/03_multi_step.png)
*Hình 8. MAPE theo horizon và chênh lệch Recursive − Direct*


- Sai số tăng nhanh theo horizon; **Direct tốt hơn Recursive với mô hình cây**, rõ từ h=6 (chênh 0,41 điểm %) và lớn nhất ở h=12 (RF +0,55, XGB +0,45); với Linear Regression hai cách gần như ngang nhau.
- **Ở h=24 mọi mô hình chỉ ngang mốc "cùng giờ hôm qua" (6,25%)**: chỉ dùng lag thì dự báo xa gần như không thêm thông tin.
- (Persistence ở h=24 trùng Seasonal vì khi đó `lag_1` cũng cách 24 giờ.)

### 3.3 Tune siêu tham số bằng `TimeSeriesSplit`
`RandomizedSearchCV` 12 cấu hình × 5 fold trên **chỉ tập train**, không gian rộng và chứa được cấu hình tương đương mặc định. Cấu hình mặc định cũng được chấm bằng đúng 5 fold đó.

MAE theo fold (MW):

| Fold | Mặc định | Đã tune |
|---|---|---|
| Fold 1 | 168,7 | 165,6 |
| Fold 2 | 155,4 | 149,2 |
| Fold 3 | 137,4 | 131,8 |
| Fold 4 | 145,1 | 139,0 |
| Fold 5 | 143,0 | 136,1 |
| Trung bình | 149,9 | 144,3 |

Kết quả trên tập test (30 feature):

| Cấu hình | MAE | RMSE | MAPE (%) |
|---|---|---|---|
| XGBoost mặc định | 138,345 | 188,684 | 0,955 |
| XGBoost đã tune | 132,131 | 181,420 | 0,911 |

Cấu hình tốt nhất: 539 cây, `max_depth=7`, `learning_rate≈0,04`, `subsample≈0,87`, `colsample_bytree≈0,90`, `min_child_weight=2`, `reg_lambda≈1,03`. Random Forest (5 cấu hình × 3 fold) chọn ra cấu hình gần như mặc định (`max_depth=24`, `max_features=0,5`), MAPE 0,934% → 0,933% (không khác biệt có ý nghĩa).

### 3.4 So sánh XGBoost – Random Forest – Linear Regression (30 feature, tập test)
| Mô hình | MAE | RMSE | MAPE (%) |
|---|---|---|---|
| XGBoost (đã tune) | 132,131 | 181,420 | 0,911 |
| Random Forest (đã tune) | 135,779 | 188,367 | 0,933 |
| Random Forest (mặc định) | 135,968 | 188,771 | 0,934 |
| XGBoost (mặc định) | 138,345 | 188,684 | 0,955 |
| Linear Regression | 147,072 | 202,333 | 1,012 |
| Naive (lag_1) | 407,741 | 525,667 | 2,808 |
| Naive (lag_24) | 921,810 | 1221,642 | 6,249 |

Kiểm tra bằng **block bootstrap theo tuần** (5.000 lần; CI 95% của chênh lệch MAE, MW; âm = A tốt hơn B):

| A | B | MAE(A) − MAE(B) (MW) | CI95 thấp | CI95 cao | Kết luận |
|---|---|---|---|---|---|
| Random Forest (mặc định) | XGBoost (mặc định) | -2,37 | -3,91 | -0,77 | A tốt hơn B |
| XGBoost (mặc định) | Linear Regression | -8,70 | -11,42 | -6,02 | A tốt hơn B |
| Random Forest (mặc định) | Linear Regression | -11,07 | -14,15 | -7,99 | A tốt hơn B |
| XGBoost (đã tune) | XGBoost (mặc định) | -6,21 | -6,92 | -5,49 | A tốt hơn B |
| Random Forest (đã tune) | Random Forest (mặc định) | -0,19 | -0,62 | 0,25 | Không khác biệt có ý nghĩa |

Các chênh lệch nhỏ vẫn có ý nghĩa **trong phạm vi tập test**, nhưng bootstrap không thay thế được việc kiểm tra ở nhiều giai đoạn khác nhau.
![Hình 9. Top-10 feature quan trọng: RF so với XGBoost](assets/figure/03_importance_rf_xgb.png)
*Hình 9. Top-10 feature quan trọng: RF so với XGBoost*


### 3.5 Mở rộng ngoài đề: đặc trưng lịch
Thêm `hour`, `dayofweek`, `month`, `is_weekend`, `is_holiday` của **thời điểm đích** (luôn biết trước nên không rò rỉ). XGBoost Direct, MAPE %:

| Horizon h | 24 lag | 24 lag + lịch | Cải thiện (điểm %) |
|---|---|---|---|
| 1 | 0,980 | 0,833 | 0,147 |
| 6 | 3,525 | 2,998 | 0,527 |
| 24 | 6,069 | 5,058 | 1,011 |

Cải thiện càng lớn khi horizon càng xa vì các lag gần đây ngày càng ít thông tin về giờ đích.

---

## 4. Trả lời ba câu hỏi

### Câu 1. So sánh XGBoost với Linear Regression

Một bước, 24 lag:

| Mô hình | MAE | RMSE | MAPE (%) |
|---|---|---|---|
| Linear Regression | 147,904 | 203,402 | 1,018 |
| XGBoost | 142,785 | 194,144 | 0,985 |

- **Khác biệt nhỏ nhưng có ý nghĩa:** XGBoost hơn 3,2% MAPE.
- **Không thắng ở mọi nơi:** XGBoost thấp hơn LR chỉ ở 12/24 giờ trong ngày. Lợi thế tập trung ở giờ tải tăng dốc buổi sáng (giờ 7: hơn 0,56 điểm %); LR tốt hơn vào buổi tối và ở hai đầu mức tải (5% cao nhất: 0,737% so với 0,799%).
- **Linear Regression học ra persistence có hiệu chỉnh:** tổng hệ số 0,991; hệ số lớn nhất ở `lag_1` (1,64). Số điều kiện của ma trận lag chỉ 143, nên đa cộng tuyến ở mức vừa phải.
- **So sánh công bằng hơn (cùng thông tin lịch):**

| Mô hình | MAPE h=1 (%) | MAPE h=24 (%) |
|---|---|---|
| Linear Regression (24 lag + lịch one-hot) | 0,972 | 5,368 |
| Linear Regression (24 lag) | 1,018 | 6,437 |
| XGBoost (24 lag + lịch) | 0,833 | 5,058 |
| XGBoost (24 lag) | 0,980 | 6,069 |

Khi LR cũng có đặc trưng lịch (one-hot), XGBoost vẫn hơn và **khoảng cách còn lớn hơn** (h=1: 0,14 điểm % so với 0,04 khi chỉ dùng lag), phù hợp với việc cây khai thác được tương tác mà mô hình cộng tính không biểu diễn được (giải thích hợp lý, chưa kiểm chứng riêng). *Lưu ý:* con số XGBoost 24 lag ở h=1 là 0,980% thay vì 0,985% ở phần 2.4 vì ở đây tập train bỏ 24 giờ đệm cuối.

**Kết luận:** XGBoost hơn Linear Regression khiêm tốn khi chỉ có lag, rõ hơn khi có đặc trưng phi tuyến/phân loại; đổi lại LR rẻ hơn nhiều (huấn luyện dưới 1 giây) và là mốc so sánh mạnh.

![Hình 10. Sai số LR và XGBoost theo giờ và theo mức tải](assets/figure/04_q1_lr_vs_xgb_theo_gio_tai.png)
*Hình 10. Sai số LR và XGBoost theo giờ và theo mức tải*

![Hình 10b. Hệ số của Linear Regression](assets/figure/04_q1_he_so_lr.png)
*Hình 10b. Hệ số của Linear Regression theo lag*


### Câu 2. Điều gì xảy ra khi tăng số lag p?

Một bước, cùng tập train/test cho mọi p:

| p | LR – MAPE (%) | XGB – MAPE (%) | LR – giây fit | XGB – giây fit |
|---|---|---|---|---|
| 1 | 2,820 | 2,836 | 0,004 | 1,237 |
| 2 | 1,459 | 3,014 | 0,005 | 1,642 |
| 3 | 1,396 | 1,507 | 0,006 | 1,538 |
| 6 | 1,370 | 1,327 | 0,008 | 1,699 |
| 12 | 1,352 | 1,153 | 0,016 | 2,438 |
| 24 | 1,018 | 0,985 | 0,046 | 4,589 |
| 48 | 0,851 | 0,927 | 0,144 | 9,016 |
| 72 | 0,838 | 0,951 | 0,299 | 13,214 |
| 168 | 0,756 | 0,928 | 1,208 | 32,992 |

![Hình 11. MAPE và thời gian huấn luyện theo p](assets/figure/04_q2_anh_huong_p.png)
*Hình 11. MAPE và thời gian huấn luyện theo p*


1. **Từ p=1 đến 24 sai số giảm mạnh nhất** (XGBoost 2,84% → 0,985%) vì mô hình bắt đầu thấy chu kỳ ngày.
2. **Sau p=24 hai mô hình đi khác nhau:** LR tiếp tục giảm (0,756% ở p=168), XGBoost bão hòa (≈0,93%); từ p ≥ 48 **LR thắng XGBoost**.
3. **Chi phí tăng gần tuyến tính theo p:** XGBoost 4,6 giây (p=24) → 33,0 giây (p=168).
4. Đa cộng tuyến tăng nhưng vừa phải (số điều kiện 30 → 143 → 387 cho p = 3, 24, 168), nên không phải lý do chính khiến XGBoost bão hòa.
5. **Điểm bất thường:** ở p=2 XGBoost (3,01%) tệ hơn p=1 (2,84%) trong khi LR cải thiện mạnh (1,46%). Giả thuyết: LR dùng được hiệu `lag_1 − lag_2` trực tiếp còn cây khó biểu diễn (chưa kiểm chứng).

Chọn lag có chủ đích và thử giả thuyết "XGBoost chưa đủ sức học ở p=168":

| Bộ lag | Số feature | Mô hình | MAE | MAPE (%) |
|---|---|---|---|---|
| 24 lag (tham chiếu) | 24 | Linear Regression | 147,904 | 1,018 |
| 24 lag (tham chiếu) | 24 | XGBoost | 142,785 | 0,985 |
| 24 lag + lag_48, lag_72, lag_168 | 27 | Linear Regression | 147,937 | 1,017 |
| 24 lag + lag_48, lag_72, lag_168 | 27 | XGBoost | 142,336 | 0,982 |
| 24 lag + lag_48…lag_168 mỗi 24h | 30 | Linear Regression | 147,938 | 1,017 |
| 24 lag + lag_48…lag_168 mỗi 24h | 30 | XGBoost | 143,410 | 0,990 |
| 168 lag (XGB 800 cây, colsample 0.4) | 168 | XGBoost | 154,288 | 1,062 |

- Chỉ thêm lag chu kỳ đơn lẻ (lag_48, lag_72, lag_168) **không giúp**; lợi của LR khi tăng p đến từ **cả khối lag liên tiếp 25–48**, không phải vài lag chu kỳ riêng lẻ.
- Giả thuyết "XGBoost thua vì chưa đủ sức học" **bị bác bỏ**: 800 cây và `colsample_bytree=0,4` còn tệ hơn (1,062%).
- **Khuyến nghị:** p = 24 (cộng rolling/lịch) cho mô hình cây; chỉ tăng p khi dùng mô hình tuyến tính.

### Câu 3. Khi nào XGBoost phù hợp hơn ARIMA?

**Kiểm tra giả định (ADF, 30.000 giờ cuối):**

| Chuỗi | ADF stat | p-value | Kết luận (5%) |
|---|---|---|---|
| Chuỗi gốc | -11,779 | 1,04×10⁻²¹ | Dừng |
| Sai phân bậc 1 | -27,431 | ≈ 0 | Dừng |
| Sai phân mùa (lag 24) | -24,757 | ≈ 0 | Dừng |

ADF bác bỏ nghiệm đơn vị ngay cả với chuỗi gốc nên không có bằng chứng cần sai phân bậc 1; tuy nhiên ADF **không kiểm tra tính mùa**, và chuỗi vẫn có chu kỳ ngày/tuần rất rõ.

**Thí nghiệm nhỏ (một bước, 336 giờ đầu của test; ARIMA/SARIMA ước lượng trên 1.500 giờ cuối của train, tham số cố định):**

| Mô hình | MAE | RMSE | MAPE (%) | Thời gian ước lượng (s) | Dữ liệu dùng để ước lượng |
|---|---|---|---|---|---|
| ARIMA(2,1,2) | 187,03 | 257,33 | 1,40 | 0,33 | 1.500 giờ |
| SARIMA(2,0,1)(1,0,1)[24] | 145,19 | 184,07 | 1,11 | 2,92 | 1.500 giờ |
| Naive (lag_1) | 335,24 | 448,60 | 2,57 | — | — |
| Linear Regression (24 lag) | 139,79 | 192,45 | 1,05 | — | 96.880 giờ |
| XGBoost (24 lag) | 148,27 | 193,99 | 1,12 | — | 96.880 giờ |

![Hình 12. Dự báo một bước: XGBoost và (S)ARIMA](assets/figure/04_q3_arima_vs_xgb.png)
*Hình 12. Dự báo một bước: XGBoost và (S)ARIMA*


**Chi phí ước lượng SARIMA(2,0,1)(1,0,1)[24]:**

| Số giờ | Thời gian SARIMA (s) |
|---|---|
| 1.500 | 3,1 |
| 6.000 | 17,5 |
| 24.000 | 63,3 |

XGBoost huấn luyện trên toàn bộ 96.880 giờ mất 4,9 giây. Thời gian SARIMA tăng gần tuyến tính theo độ dài chuỗi (nội suy thô cho khoảng vài phút ở ~97.000 giờ, **chưa đo trực tiếp**); SARIMA với chu kỳ tuần (m=168) **chưa được thử**.

**Kết luận:** ở dự báo một bước ngắn hạn trên dữ liệu này **XGBoost không vượt SARIMA** (SARIMA có RMSE thấp nhất, LR có MAPE thấp nhất trên đoạn thử). **XGBoost phù hợp hơn khi:**
1. cần **nhiều biến giải thích** ngoài chuỗi (lịch, ngày lễ, thời tiết; đặc trưng lịch giảm MAPE h=24 từ 6,07% xuống 5,06%), điều ARIMA đơn biến không làm được (cần ARIMAX/SARIMAX);
2. cần **dự báo nhiều bước kiểu Direct** và quan hệ phi tuyến/tương tác;
3. có **nhiều chuỗi hoặc rất nhiều dữ liệu**, cần huấn luyện nhanh và ổn định;
4. không muốn phụ thuộc vào giả định tính dừng và việc chọn bậc (p,d,q).

**ARIMA/SARIMA phù hợp hơn khi** chuỗi ngắn, chỉ có một biến, dự báo 1 bước, cần khoảng tin cậy có cơ sở xác suất và mô hình diễn giải được.

---

## 5. Các điểm đã chỉnh sửa/hoàn thiện so với bản làm riêng của nhóm

| # | Vấn đề trong bản gốc | Cách xử lý |
|---|---|---|
| 1 | Ba cách tiền xử lý khác nhau (`interpolate` so với `ffill`), số dòng test lệch (24.255 so với 24.221) và có nhãn `y` là giá trị tự điền | Thống nhất một pipeline (`utils/common.py`), gắn cờ giờ điền, loại khỏi nhãn |
| 2 | Bản tune của CV02: nhận xét ghi MAE giảm xuống 132,27 nhưng kết quả in ra cho thấy bản tune **tệ hơn** mặc định (152,90 so với 143,67); lưới hẹp loại trừ luôn cấu hình mặc định | Không gian tìm kiếm rộng hơn, chấm mặc định bằng cùng CV, nhận xét dựa trên số thật |
| 3 | Kết luận Câu 1 (bản thành viên 3) nói XGBoost thường thắng LR, nhưng chính bảng của họ cho thấy LR thắng ở p lớn (p=168: 0,756% so với 0,954%) và không giải thích | Phân tích đầy đủ theo giờ, mùa, mức tải, cùng thông tin lịch; giải thích hiện tượng p lớn |
| 4 | Số lag so sánh trên các tập train khác nhau theo p | Mọi p dùng đúng cùng dòng train/test |
| 5 | Feature importance chỉ dùng gain, nhận xét "dự báo trễ" không được đo | Thêm permutation importance và phép kiểm tra độ trễ bằng số |
| 6 | Chưa có EDA/ACF làm cơ sở chọn lag; chưa có phân tích sai số | Thêm EDA, ACF/PACF, phân tích sai số theo giờ/ngày/mùa |
| 7 | So sánh RF/XGB/LR chỉ nhìn chênh lệch số, chưa biết có phải nhiễu | Block bootstrap theo tuần |
| 8 | Câu 3 chỉ nêu lý thuyết | Thí nghiệm ARIMA/SARIMA, kiểm định ADF, đo chi phí tính toán |
| 9 | Chưa có đặc trưng lịch, README, môi trường chạy lại | Thêm đặc trưng lịch (mở rộng), README, `requirements.txt`, cấu trúc thư mục rõ ràng |

## 6. Hạn chế

1. **Một lần chia train/test duy nhất.** Test (2015-10 → 2018-08) có mức tải thấp hơn train do xu hướng giảm dài hạn, nên MAPE không phải con số chung cho mọi giai đoạn. Bootstrap chỉ đo nhiễu trong riêng tập test.
2. **Không có biến thời tiết**, vốn là yếu tố chi phối tải điện; mọi kết quả chỉ dựa trên lịch sử tải và lịch.
3. **Tune còn nhẹ:** XGBoost 12 cấu hình, Random Forest 5 cấu hình; chưa tune Linear Regression/lag theo cách nào khác. Mỗi cấu hình chỉ chạy với một seed.
4. **Thí nghiệm ARIMA hạn chế:** chỉ 336 giờ đánh giá, tham số cố định, ARIMA/SARIMA thấy 1.500 giờ còn XGBoost thấy ~97.000 giờ; chưa thử SARIMA với chu kỳ tuần hay SARIMAX có biến ngoại sinh.
5. **Một số giải thích mang tính giả thuyết** (đã đánh dấu trong báo cáo), ví dụ lý do rolling giúp XGBoost nhiều hơn, lý do LR tốt hơn ở p lớn và bất thường ở p=2.
6. 27 giờ thiếu được `ffill`, ảnh hưởng không đáng kể (0,022%) nhưng chưa kiểm tra độ nhạy.

## 7. Tái lập kết quả
Mở `Lab3_XGBoost_Bai_Hoan_Chinh.ipynb` ở thư mục `Lab_3` rồi chọn *Run All* (Phần III là phần lâu nhất, khoảng 30 phút trên máy 1 CPU). Notebook ghi hình vào `assets/figure/` và bảng vào `assets/tables/`; Phần IV dùng lại `data/preprocessed/pred_test_models.csv` do Phần III sinh ra. Seed cố định 42. Lưu ý: file notebook chính được lưu **chưa có output**; số liệu báo cáo lấy từ các bảng CSV và hình đã sinh ra bởi cùng mã nguồn (`utils/`), nên sau khi chạy lại cần đối chiếu số liệu. Xem `README.md` để biết cấu trúc thư mục.

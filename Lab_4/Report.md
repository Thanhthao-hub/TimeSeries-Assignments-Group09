# BÁO CÁO LAB 4 - DỰ BÁO CHUỖI THỜI GIAN ĐA BIẾN

## 1. Mục tiêu

Lab 4 triển khai dự báo chuỗi thời gian đa biến trên hai bài toán: dự báo tải điện từ dữ liệu điện và thời tiết; dự báo tốc độ giao thông tại nhiều trạm cảm biến. Mục tiêu là khảo sát đặc điểm dữ liệu, xây dựng mô hình, đánh giá trên dữ liệu chưa sử dụng để huấn luyện và so sánh hiệu quả dự báo bằng MAE, RMSE và MAPE.

Bài thực hành sử dụng VAR, XGBoost và LSTM. Bài nâng cao sử dụng Persistence, Ridge và LSTM. Các thực nghiệm được thực hiện bằng Python 3.11.9 trên CPU, với dữ liệu và mã nguồn trong project. Số liệu trong báo cáo được ghi nhận từ output của hai Notebook chính `lab4_thuc_hanh.ipynb` và `lab4_nang_cao.ipynb`, làm tròn theo mức hiển thị trong Notebook; hình nằm trong `assets/figure/`.

## 2. Bài tập thực hành: Dự báo tải điện và thời tiết

### 2.1. Dữ liệu và tiền xử lý

Dữ liệu Electricity Load Diagrams 2011-2014 của UCI gồm công suất điện (kW) tại 370 khách hàng, ghi nhận mỗi 15 phút. Dữ liệu thời tiết lịch sử tại Lisbon được lấy từ Open-Meteo trong giai đoạn 2012-2014. Lisbon được chọn làm địa điểm đại diện, không phải vị trí đã xác minh của từng khách hàng.

Script `check_weather.py` kiểm tra dữ liệu thời tiết. Script `process_electricity.py` cộng công suất của các khách hàng tại từng mốc 15 phút, lấy trung bình theo giờ đối với các giờ đủ bốn mốc, xử lý chuyển giờ mùa hè (DST), chuyển sang UTC và ghép với thời tiết theo mốc thời gian. Giờ UTC còn thiếu sau xử lý DST được điền bằng giá trị tải điện trước đó (Forward Fill) và đánh dấu bằng `was_imputed`.

Nhãn giờ được quy ước là đầu khoảng gom nhóm, trái đóng và phải mở. Giá trị tải điện của một giờ chỉ được sử dụng để dự báo sau khi giờ đó kết thúc. File tích hợp `data/preprocessed/electricity_weather_hourly.csv` có 26.304 dòng từ 01/01/2012 00:00 đến 31/12/2014 23:00 (UTC), không còn ô thiếu hoặc mốc trùng; trong đó có 6 giá trị tải điện được điền.

| Biến | Đơn vị | Nhỏ nhất | Trung bình | Lớn nhất |
|---|---|---:|---:|---:|
| Tải điện | kW | 88.052,650 | 219.821,140 | 448.148,758 |
| Nhiệt độ | °C | 1,900 | 16,264 | 37,800 |
| Độ ẩm tương đối | % | 15,000 | 75,888 | 100,000 |
| Tốc độ gió | km/h | 0,000 | 17,196 | 57,700 |

*Bảng 1. Thống kê mô tả toàn bộ dữ liệu đã tích hợp (Notebook thực hành, Cell 2).* 

Dữ liệu được chia theo thứ tự thời gian, không xáo trộn:

| Tập dữ liệu | Số giờ | Số giá trị tải điện được điền | Số mẫu XGBoost/LSTM |
|---|---:|---:|---:|
| Huấn luyện (70%) | 18.412 | 4 | 18.383 |
| Xác thực (15%) | 3.946 | 0 | 3.946 |
| Kiểm tra (15%) | 3.946 | 2 | 3.944 |
| **Tổng cộng** | **26.304** | **6** | **26.273** |

*Bảng 2. Phân chia dữ liệu và số mẫu sau tạo cửa sổ (Cell 4, 16).*

Các giá trị tải điện được điền không được sử dụng làm nhãn mục tiêu cho XGBoost và LSTM hoặc để tính sai số. VAR giữ các mốc này trong tập huấn luyện nhằm bảo toàn lưới thời gian liên tục.

### 2.2. Khám phá dữ liệu

Phân tích khám phá (EDA) chỉ sử dụng tập huấn luyện. Sau khi bỏ bốn dòng có tải điện được điền, còn 18.408 quan sát gốc để tính thống kê.

![Biến động tải điện theo giờ và trung bình ngày](assets/figure/bai_tap_thuc_hanh/load_overview.png)
*Hình 1. Biến động tải điện theo giờ và tải điện trung bình theo ngày trên tập huấn luyện.*

Trục ngang biểu diễn thời gian, trục dọc biểu diễn tải điện (kW). Tải điện quan sát dao động từ 91.894,40 đến 448.148,76 kW. Có 767 ngày đủ 24 mốc UTC, trong đó 765 ngày đủ 24 giá trị quan sát gốc. Ngày 05/07/2013 có tải điện trung bình cao nhất, đạt 314.672,37 kW. Các giá trị được điền không tham gia tính trung bình ngày.

Giá trị ngoại lệ được xác định bằng phương pháp IQR, với ngưỡng dưới Q1 − 1,5 × IQR và ngưỡng trên Q3 + 1,5 × IQR.

| Biến | Số ngoại lệ | Tỷ lệ (%) |
|---|---:|---:|
| Tải điện | 14 | 0,076 |
| Nhiệt độ | 152 | 0,826 |
| Độ ẩm | 51 | 0,277 |
| Tốc độ gió | 81 | 0,440 |

*Bảng 3. Kết quả phát hiện ngoại lệ trên tập huấn luyện (Cell 8).*

Các ngoại lệ được giữ lại vì IQR chỉ xác định giá trị khác biệt về mặt thống kê, không chứng minh dữ liệu bị sai.

![Chu kỳ tải điện theo ngày và tuần](assets/figure/bai_tap_thuc_hanh/seasonality.png)

*Hình 2. Tải điện trung bình theo giờ trong ngày và ngày trong tuần, theo giờ địa phương Bồ Đào Nha.*

Tải điện trung bình cao nhất vào 18:00 (290.562,37 kW) và thấp nhất vào 04:00 (114.417,02 kW). Tải điện trung bình cuối tuần thấp hơn ngày làm việc 1,27%; thứ Sáu cao nhất và Chủ nhật thấp nhất. Kết quả là cơ sở lựa chọn cửa sổ lịch sử 24 giờ, nhưng không chứng minh đây là độ dài tối ưu.

![Biểu đồ tải điện - nhiệt độ và ma trận tương quan](assets/figure/bai_tap_thuc_hanh/load_weather_correlation.png)

*Hình 3. Mối liên hệ giữa tải điện và nhiệt độ; ma trận tương quan Pearson của bốn biến.*

| Biến thời tiết | Hệ số Pearson với tải điện |
|---|---:|
| Nhiệt độ | 0,659 |
| Độ ẩm | -0,574 |
| Tốc độ gió | 0,074 |

*Bảng 4. Tương quan trên 18.408 quan sát huấn luyện (Cell 12).*

Nhiệt độ có tương quan tuyến tính mạnh nhất với tải điện trong ba biến thời tiết. Độ ẩm có tương quan âm, còn tốc độ gió có tương quan tuyến tính yếu. Tương quan cùng thời điểm không chứng minh quan hệ nhân quả hay khả năng dự báo của từng biến.

### 2.3. Chuẩn hóa và tạo đặc trưng

StandardScaler được khớp trên 18.408 quan sát huấn luyện không bị điền, sau đó áp dụng cùng tham số cho cả ba tập. Công thức chuẩn hóa là `z = (x − μ)/σ`; dự báo tải điện được chuyển ngược về kW bằng `x = zσ + μ` trước khi đánh giá.

Mỗi mẫu sử dụng 24 giờ lịch sử để dự báo tải điện tại giờ tiếp theo. Cửa sổ dịch một giờ và các mẫu được chia theo thời điểm mục tiêu.

| Mô hình | Dữ liệu đầu vào | Đầu ra |
|---|---|---|
| VAR | Bốn biến tại các bậc trễ được chọn | Bốn biến ở giờ tiếp theo; chỉ đánh giá tải điện |
| XGBoost | 96 đặc trưng trễ và 3 đặc trưng bổ sung | Tải điện giờ tiếp theo |
| LSTM | 24 bước thời gian × 4 biến | Tải điện giờ tiếp theo |

Ba đặc trưng bổ sung của XGBoost là trung bình trượt 6 giờ, độ lệch chuẩn trượt 24 giờ và xu hướng tải điện `load_t − load_(t−24)`. Đặc trưng xu hướng cần thêm một mốc trước cửa sổ 24 giờ. XGBoost và LSTM sử dụng cùng các thời điểm mục tiêu để so sánh.

### 2.4. Xây dựng và huấn luyện mô hình

#### 2.4.1. VAR

VAR mô hình hóa quan hệ tuyến tính giữa các biến và các giá trị trễ. Kiểm định ADF được thực hiện trên tập huấn luyện với giả thuyết H0 là chuỗi có nghiệm đơn vị, mức ý nghĩa 5%.

| Biến | Thống kê ADF | p-value |
|---|---:|---:|
| Tải điện | -3,426760 | 0,0100798 |
| Nhiệt độ | -4,015704 | 0,00133048 |
| Độ ẩm | -8,433037 | 1,84802 × 10⁻¹³ |
| Tốc độ gió | -11,678812 | 1,76153 × 10⁻²¹ |

*Bảng 5. Kiểm định ADF (Cell 18).*

Cả bốn biến bác bỏ H0 ở mức 5%, nên thực nghiệm sử dụng dữ liệu mức, không sai phân. ADF không kiểm tra đầy đủ mọi điều kiện của tính dừng.

AIC và BIC đều đề xuất bậc trễ 24 trong phạm vi khảo sát từ 0 đến 24. VAR(24) có 18.388 quan sát dùng để ước lượng, 4 phương trình và 388 hệ số hồi quy. AIC khi khớp mô hình là -18,0340, BIC là -17,8690. Mô hình thỏa điều kiện ổn định với giá trị nhỏ nhất của modulus nghiệm VAR là 1,000183 (ngoài đường tròn đơn vị). Bậc trễ nằm tại giới hạn khảo sát nên không khẳng định tối ưu tuyệt đối.

#### 2.4.2. XGBoost

XGBoost sử dụng các cây hồi quy được xây dựng tuần tự. Thực nghiệm khảo sát `max_depth` bằng 3, 5 và 7, giới hạn 1.000 vòng boosting, learning rate 0,05 và Early Stopping với 30 vòng không cải thiện RMSE xác thực.

| max_depth | Số vòng tốt nhất | Số vòng đã huấn luyện | RMSE xác thực (kW) |
|---:|---:|---:|---:|
| 3 | 1.000 | 1.000 | 5.025,207 |
| 5 | 255 | 285 | 4.863,803 |
| 7 | 147 | 177 | 4.863,200 |

*Bảng 6. Kết quả lựa chọn siêu tham số XGBoost (Cell 24).*

Cấu hình độ sâu 7 được chọn theo RMSE xác thực thấp nhất, sử dụng 147 vòng boosting tốt nhất. Chênh lệch với độ sâu 5 chỉ khoảng 0,60 kW (0,012%), chưa đủ cơ sở khẳng định cấu hình này vượt trội rõ rệt.

![Đường cong huấn luyện XGBoost](assets/figure/bai_tap_thuc_hanh/xgboost_learning_curve.png)

*Hình 4. RMSE huấn luyện và xác thực theo vòng boosting của XGBoost.*

Ở vòng tốt nhất, RMSE huấn luyện và xác thực lần lượt là 3.436,32 và 4.863,20 kW. Sau vòng này, sai số huấn luyện tiếp tục giảm nhưng sai số xác thực tăng, cho thấy dấu hiệu Overfitting. Early Stopping giúp chọn số vòng sử dụng khi dự báo.

Phân tích Feature Importance trên 147 vòng tốt nhất xác định `load_lag_24`, `load_lag_23` và `load_lag_1` là ba đặc trưng có Gain cao nhất. Tổng tỷ trọng Total Gain của các nhóm thời tiết là 0,395%, trong đó nhiệt độ cao nhất (0,309%); các đặc trưng từ tải điện chiếm 99,605%. Điều này phản ánh thông tin được sử dụng trong các lần chia cây, không phải tỷ lệ đóng góp trực tiếp vào độ chính xác.

#### 2.4.3. LSTM

Mô hình có kiến trúc LSTM(64) → LSTM(32) → Dense(1), tổng cộng 30.497 tham số huấn luyện. Sử dụng MSE Loss, Adam, learning rate 0,001, batch size 128, tối đa 30 epoch và Early Stopping với patience 5 epoch.

![Đường cong huấn luyện LSTM dự báo tải điện](assets/figure/bai_tap_thuc_hanh/lstm_learning_curve.png)

*Hình 5. MSE huấn luyện và xác thực trên dữ liệu tải điện đã chuẩn hóa.*

Mô hình đạt MSE xác thực thấp nhất tại epoch 17 (0,011245), dừng tại epoch 22 và phục hồi trọng số tốt nhất. Từ epoch 17 đến 22, MSE huấn luyện giảm từ 0,011594 xuống 0,010594, trong khi MSE xác thực tăng lên 0,011756. Đây là dấu hiệu Overfitting sau epoch tốt nhất.

### 2.5. Backtesting và đánh giá

Cả ba mô hình sử dụng dự báo một bước cuốn chiếu (Walk-forward Forecasting) với các tham số cố định. VAR cập nhật lịch sử bằng quan sát đã có; XGBoost và LSTM sử dụng các cửa sổ quá khứ được tạo sẵn, tương đương dự báo một bước với lịch sử quan sát cập nhật. Không dùng nhãn tương lai để tạo đầu vào cho cùng một dự báo, không dùng tập kiểm tra để lựa chọn siêu tham số.

Các chỉ số đánh giá gồm:

- MAE: trung bình trị tuyệt đối của sai số, đơn vị kW.
- RMSE: căn bậc hai của trung bình bình phương sai số, đơn vị kW, nhạy hơn với sai số lớn.
- MAPE: trung bình tỷ lệ sai số tuyệt đối so với giá trị thực tế, tính theo phần trăm.

Các chỉ số càng thấp càng tốt khi so sánh trên cùng tập mục tiêu.

| Mô hình | MAE (kW) | RMSE (kW) | MAPE (%) |
|---|---:|---:|---:|
| VAR(24) | 5.122,225 | 6.977,065 | 2,475 |
| XGBoost | **3.449,983** | **4.863,200** | **1,611** |
| LSTM | 6.340,562 | 8.614,728 | 2,923 |

*Bảng 7. Kết quả trên 3.946 mẫu xác thực (Cell 36).*

![So sánh dự báo trên tập xác thực](assets/figure/bai_tap_thuc_hanh/validation_forecasts.png)

*Hình 6. Tải điện thực tế và dự báo của ba mô hình trong 168 giờ đầu tập xác thực.*

| Mô hình | MAE (kW) | RMSE (kW) | MAPE (%) |
|---|---:|---:|---:|
| VAR(24) | 6.451,381 | 9.100,399 | 3,002 |
| XGBoost | **4.124,886** | **6.012,502** | **1,847** |
| LSTM | 9.565,476 | 12.448,246 | 4,168 |

*Bảng 8. Kết quả trên 3.944 mẫu kiểm tra hợp lệ (Cell 38).*

![So sánh dự báo trên tập kiểm tra](assets/figure/bai_tap_thuc_hanh/test_forecasts.png)

*Hình 7. Tải điện thực tế và dự báo của ba mô hình trong 168 giờ đầu tập kiểm tra.*

XGBoost đạt cả ba chỉ số thấp nhất trên tập xác thực và kiểm tra. RMSE kiểm tra của cả ba mô hình đều cao hơn RMSE xác thực: XGBoost tăng 1.149,30 kW, VAR tăng 2.123,33 kW, LSTM tăng 3.833,52 kW. Hai tập thuộc các giai đoạn khác nhau; chưa đủ căn cứ để xác định nguyên nhân của chênh lệch. Các biểu đồ chỉ minh họa một khoảng thời gian, còn các chỉ số được tính trên toàn bộ mẫu hợp lệ.

### 2.6. Trả lời câu hỏi phân tích

**1. Biến thời tiết nào có mối liên hệ mạnh nhất với tải điện?** Nhiệt độ có trị tuyệt đối của Pearson lớn nhất (0,659). Kết quả không chứng minh tác động nhân quả.

**2. Khi nào VAR dự báo chưa tốt?** Nhóm biến động mạnh được xác định từ phân vị 90% của độ thay đổi tải điện tuyệt đối so với giờ trước (ngưỡng 45.487,89 kW). MAE của VAR trên 395 mẫu biến động mạnh là 11.882,34 kW, cao hơn nhóm 3.548 mẫu dưới ngưỡng (5.843,61 kW); một mẫu thiếu quan sát gốc để tính biến động bị loại khỏi phân tích này. VAR có hạn chế trong mô hình hóa quan hệ phi tuyến, nhưng kết quả không xác định nguyên nhân của sai số.

**3. XGBoost học được thông tin gì từ thời tiết?** Nhiệt độ, độ ẩm và tốc độ gió lần lượt chiếm 0,309%, 0,050% và 0,036% Total Gain. Mô hình có khả năng khai thác các quan hệ phi tuyến và tương tác với lịch sử tải điện, song Total Gain không xác định chiều tác động hay mức cải thiện độ chính xác do riêng thời tiết mang lại.

**4. LSTM học được chu kỳ nào?** Hệ số tự tương quan tại độ trễ 24 giờ của chuỗi thực tế và chuỗi dự báo lần lượt là 0,985 và 0,987; tại độ trễ 168 giờ là 0,974 và 0,976. Chuỗi dự báo tái hiện khá sát đặc điểm tự tương quan ngày và tuần, nhưng với cửa sổ 24 giờ và lịch sử thực tế cập nhật, chưa đủ căn cứ khẳng định LSTM trực tiếp ghi nhớ toàn bộ chu kỳ tuần.

**5. LSTM có bị Overfitting không?** Có dấu hiệu sau epoch 17, khi MSE huấn luyện giảm nhưng MSE xác thực tăng. Early Stopping phục hồi trọng số tại epoch tốt nhất.

**6. Machine Learning và Deep Learning khác nhau thế nào trong bài toán này?** XGBoost học từ 99 đặc trưng được xây dựng trước bằng các cây hồi quy, trong khi LSTM học biểu diễn chuỗi trực tiếp từ đầu vào 24 × 4. Trong cấu hình thực nghiệm, RMSE kiểm tra của XGBoost (6.012,502 kW) thấp hơn LSTM (12.448,246 kW). Kết quả không có nghĩa Machine Learning luôn tốt hơn Deep Learning.

## 3. Bài tập nâng cao: Dự báo giao thông METR-LA

### 3.1. Dữ liệu và tiền xử lý

METR-LA gồm 34.272 mốc thời gian từ 01/03/2012 00:00 đến 27/06/2012 23:55, ghi tốc độ giao thông mỗi 5 phút tại 207 trạm. Đơn vị tốc độ được trình bày theo quy ước METR-LA chuẩn là mph (dặm/giờ); bản CSV không chứa metadata để xác minh độc lập nguồn tải và đơn vị, và thực nghiệm không thực hiện chuyển đổi đơn vị.

Trong 7.094.304 giá trị, có 575.302 giá trị bằng 0 (8,109%); không có NaN, giá trị âm hoặc vô cực. Có 2.148 mốc toàn bộ trạm bằng 0. Theo quy ước thực nghiệm, chỉ giá trị hữu hạn và lớn hơn 0 được coi là hợp lệ; không khẳng định mọi số 0 đều là lỗi cảm biến.

Script `process_traffic.py` kiểm tra dữ liệu gốc. Notebook thực hiện chia tập 70/15/15 theo thời gian, điền giá trị đầu vào bằng Forward Fill tối đa 3 bước (15 phút), sau đó dùng trung bình từng trạm trên tập huấn luyện cho các giá trị còn thiếu. Có 57.323 giá trị được điền bằng Forward Fill và 517.979 giá trị được điền bằng trung bình. Chuẩn hóa sử dụng tham số của tập huấn luyện. Mặt nạ nhãn hợp lệ được giữ riêng để không tính sai số hoặc huấn luyện trên nhãn được điền.

| Tập dữ liệu | Số mốc thời gian | Số mẫu dự báo | Tỷ lệ nhãn hợp lệ (%) |
|---|---:|---:|---:|
| Huấn luyện | 23.990 | 23.966 | 92,870 |
| Xác thực | 5.141 | 5.129 | 91,635 |
| Kiểm tra | 5.141 | 5.129 | 87,546 |

*Bảng 9. Phân chia dữ liệu và tạo cửa sổ METR-LA (Notebook nâng cao, Cell 4, 6).*

Mỗi mẫu sử dụng 13 mốc từ t−12 đến t của lịch sử, tương ứng khoảng thời gian 60 phút giữa hai đầu mút, để dự báo tốc độ tại toàn bộ 207 trạm ở t+3, t+6 và t+12 (15, 30, 60 phút). Mốc phát hành và các nhãn tương lai thuộc cùng một tập; lịch sử được phép lấy các quan sát đã có từ tập trước.

### 3.2. Các mô hình dự báo

| Mô hình | Phương pháp |
|---|---|
| Persistence | Giữ nguyên tốc độ tại mốc phát hành sau xử lý thiếu cho cả ba chân trời; không cần huấn luyện. |
| Ridge | Hồi quy tuyến tính điều chuẩn L2 với alpha = 1; sử dụng 13 mốc của từng trạm, huấn luyện 621 mô hình (207 trạm × 3 chân trời). |
| LSTM | Sử dụng đồng thời 13 mốc của toàn bộ 207 trạm, một lớp LSTM(64) và Dense(621), đầu ra 3 × 207. |

LSTM sử dụng Masked MSE (chỉ tính trên nhãn hợp lệ), Adam, learning rate 0,001, batch size 128, tối đa 15 epoch và Early Stopping với patience 3. Các mẫu huấn luyện được xáo trộn sau khi chia tập, giữ nguyên thứ tự bên trong từng cửa sổ.

![Đường cong huấn luyện LSTM dự báo giao thông](assets/figure/bai_tap_nang_cao/lstm_learning_curve.png)

*Hình 8. MSE huấn luyện và xác thực của LSTM trên dữ liệu tốc độ đã chuẩn hóa.*

MSE xác thực tốt nhất là 0,476610 tại epoch 10. Mô hình dừng sớm ở epoch 13, khi MSE xác thực tăng lên 0,482558 còn MSE huấn luyện giảm từ 0,364345 xuống 0,354812. Kết quả cho thấy dấu hiệu Overfitting sau epoch tốt nhất; trọng số epoch 10 được phục hồi để dự báo.

### 3.3. Kết quả đánh giá

Ba mô hình tạo dự báo có kích thước (5.129, 3, 207), được chuyển về đơn vị tốc độ gốc và đánh giá với cùng mặt nạ hợp lệ. Số nhãn hợp lệ ở chân trời 15, 30 và 60 phút lần lượt là 929.493, 929.480 và 929.458. Tỷ lệ hợp lệ trên toàn bộ nhãn kiểm tra là 87,546%.

| Chân trời | Mô hình | MAE (mph) | RMSE (mph) | MAPE (%) |
|---|---|---:|---:|---:|
| 15 phút | Persistence | 3,455 | 6,339 | **8,427** |
| 15 phút | Ridge | **3,259** | **5,904** | 8,640 |
| 15 phút | LSTM | 3,809 | 6,284 | 10,332 |
| 30 phút | Persistence | 4,138 | 7,922 | **10,598** |
| 30 phút | Ridge | 4,020 | 7,298 | 11,365 |
| 30 phút | LSTM | **4,009** | **6,777** | 11,143 |
| 60 phút | Persistence | 5,268 | 10,140 | 14,121 |
| 60 phút | Ridge | 5,192 | 9,013 | 15,491 |
| 60 phút | LSTM | **4,423** | **7,596** | **12,602** |

*Bảng 10. Kết quả trên tập kiểm tra METR-LA (Cell 12, 14); in đậm chỉ số thấp nhất trong từng chân trời.*

![So sánh RMSE theo chân trời](assets/figure/bai_tap_nang_cao/rmse_comparison.png)

*Hình 9. RMSE của Persistence, Ridge và LSTM tại 15, 30 và 60 phút.*

Ridge có MAE và RMSE thấp nhất ở 15 phút; LSTM đạt MAE và RMSE thấp nhất ở 30 phút và cả ba chỉ số thấp nhất ở 60 phút. Persistence có MAPE thấp nhất ở 15 và 30 phút. RMSE của cả ba mô hình tăng theo chân trời dự báo. Kết quả phản ánh cả sự khác nhau về phương pháp và lượng thông tin đầu vào, không chỉ kiến trúc của mô hình.

![Minh họa dự báo tốc độ giao thông tại một trạm](assets/figure/bai_tap_nang_cao/traffic_forecast.png)

*Hình 10. Minh họa dự báo 15 phút tại trạm có nhiều nhãn hợp lệ nhất trong 288 mốc kiểm tra đầu tiên.*

Trục ngang biểu diễn thời điểm mục tiêu, trục dọc biểu diễn tốc độ giao thông. Đường thực tế bị ngắt tại nhãn không hợp lệ, không phải lỗi vẽ biểu đồ. Hình chỉ minh họa một trạm; kết luận định lượng sử dụng toàn bộ các trạm và nhãn kiểm tra hợp lệ. MAPE có thể nhạy với tốc độ thực tế nhỏ nên cần xem xét cùng MAE và RMSE.

## 4. Kết luận và giới hạn

Bài thực hành đã triển khai và so sánh VAR, XGBoost và LSTM cho dự báo tải điện một giờ tiếp theo. XGBoost đạt sai số thấp nhất trong phạm vi dữ liệu và cấu hình khảo sát. Bài nâng cao thực hiện dự báo tốc độ đồng thời tại 207 trạm với ba chân trời; Ridge có RMSE thấp nhất ở 15 phút, LSTM có RMSE thấp nhất ở 30 và 60 phút. Không có một mô hình luôn tốt nhất cho mọi chân trời và mọi chỉ số.

Các giới hạn cần lưu ý là tính đại diện của thời tiết Lisbon, quy ước gom nhóm thời gian và xử lý DST, quy ước loại nhãn bằng 0 trong METR-LA, cũng như phạm vi siêu tham số được khảo sát. Kết quả chỉ áp dụng cho những dữ liệu, cấu hình và quy trình đánh giá đã thực nghiệm, không khẳng định ưu thế phổ quát hay quan hệ nhân quả. Báo cáo sử dụng kết quả của lần chạy Notebook đã lưu; khi thay đổi môi trường hoặc huấn luyện lại, cần đối chiếu lại số liệu và biểu đồ.

# Chọn ngưỡng và so sánh ba mô hình điều phối BANKING77

**Macro-F1 validation của SVM từ đơn trên giao diện là 89,44%** (log làm tròn thành `0.8944`). **90,14% là Macro-F1 test của bộ SVM cuối**. Hai phép đo dùng hai phiên bản mô hình và hai tập đánh giá khác nhau. Bảng 1 dùng để đối chiếu với giao diện. Bảng 3 cho biết điều gì xảy ra khi dùng từng bộ điều phối đã huấn luyện. Số liệu thuộc lần huấn luyện ghi kết quả lúc 15:45 ngày 25/12/2026.

## 1. Kết quả chọn cấu hình hiển thị trên giao diện

BANKING77 có 77 ý định, được ánh xạ vào 8 trợ lý. Từ 10.003 câu train gốc, dự án chia phân tầng theo ý định (seed 42) thành **8.502 câu train** và **1.501 câu validation**. Tập test có **3.080 câu**. Accuracy là tỷ lệ câu có ý định đứng đầu đúng. Macro-F1 là trung bình F1 của 77 ý định, mỗi ý định có trọng số bằng nhau.

**Bảng 1.** Cấu hình tốt nhất của từng phép thử sau khi học trên 8.502 câu, trước bước hiệu chỉnh xác suất. Độ trễ là trung vị thời gian dự đoán từng câu trên 200 câu test đầu tiên, đo bằng một luồng trong lần chạy này.

| Phép thử | Accuracy validation | Macro-F1 validation | Accuracy test | Macro-F1 test | Độ trễ (ms/câu) |
|---|---:|---:|---:|---:|---:|
| E1 Naive Bayes | 82,94% | 82,20% | 81,95% | 81,84% | 7,63 |
| E2 SVM từ đơn | 89,67% | 89,44% | 89,16% | 89,16% | 1,14 |
| E2 SVM từ đơn + cụm 2 từ | 89,14% | 89,28% | 88,99% | 89,01% | 1,21 |
| E3 Random Forest | 85,88% | 85,88% | 86,88% | 86,82% | 51,71 |

Bốn dòng tóm tắt **28 cấu hình đã thử**. E1 lấy cấu hình tốt nhất trong 8 cấu hình MNB. E2 lấy một cấu hình cho mỗi cách tạo đặc trưng TF-IDF của SVM (6 cấu hình từ đơn và 6 cấu hình có thêm cụm hai từ). E3 lấy cấu hình tốt nhất trong 8 cấu hình Random Forest. SVM từ đơn được chọn làm mặc định theo Macro-F1 validation.

Với Random Forest, **85,88%** là Macro-F1 dùng để chọn cấu hình trên validation. Cấu hình bỏ từ dừng tốt nhất đạt **83,97%** ở cùng số cây (300) và cùng số mẫu tối thiểu mỗi lá (1). Chỉ cấu hình thắng được dùng để chọn ngưỡng **0,28**.

## 2. Chọn ngưỡng riêng cho từng mô hình

1. **Chọn cấu hình trên validation.** MNB dùng từ đơn và cụm hai từ, bỏ từ dừng, `alpha=0.03`. SVM dùng từ đơn, giữ từ dừng, `C=1`. Random Forest thử 100 hoặc 300 cây, mỗi lá có tối thiểu 1 hoặc 2 mẫu. Mỗi tổ hợp được thử cả giữ và bỏ từ dừng, dùng cùng n-gram từ đơn và cùng 1.501 câu validation. Kết quả của cả 28 cấu hình nằm ở cuối báo cáo.
2. **Tính độ tin cậy cho 1.501 câu validation.** Với mỗi câu, lấy xác suất cao nhất trong 77 ý định. MNB và SVM dùng hiệu chỉnh sigmoid qua kiểm định chéo 5 phần trên 8.502 câu train. Random Forest dùng trung bình xác suất từ 300 cây. Ba cách phân loại có thể cho điểm tin cậy khác nhau trên cùng một câu.
3. **Thử 100 ngưỡng từ 0,00 đến 0,99, cách nhau 0,01.** Nếu độ tin cậy lớn hơn hoặc bằng ngưỡng, hệ thống tự chuyển đến trợ lý phụ trách ý định đứng đầu. Dưới ngưỡng, hệ thống hỏi lại và gợi ý ba ý định. Tỷ lệ chuyển sai bằng **số câu chuyển nhầm trợ lý / số câu tự chuyển**. Tỷ lệ hỏi lại bằng **số câu hỏi lại / tổng số câu**. Hai ý định có thể thuộc cùng một trợ lý, nên dự đoán sai ý định vẫn có thể chuyển đúng trợ lý.
4. **Chọn ngưỡng nhỏ nhất có ít nhất một câu tự chuyển và tỷ lệ chuyển sai ≤ 2%.** Trong các ngưỡng đạt mục tiêu, lựa chọn này tự chuyển được nhiều câu nhất. Nếu cả lưới không có ngưỡng thỏa mãn, quy trình lấy ngưỡng đầu tiên có tỷ lệ sai thấp nhất. Trường hợp tự chuyển 0 câu được quy ước tỷ lệ sai bằng 0 và có thể xuất hiện trong phương án dự phòng.
5. **Giữ ngưỡng khi huấn luyện lại trên 10.003 câu.** Ngưỡng thu được là **0,62 cho MNB**, **0,48 cho SVM** và **0,28 cho Random Forest**. Mục tiêu 2% được kiểm tra trên validation. Mức sai thực tế trên test được đo riêng cho từng mô hình.

**Bảng 2.** Ba ngưỡng liền nhau quanh điểm được chọn của từng mô hình trên cùng 1.501 câu validation.

| Mô hình | Ngưỡng | Tự chuyển | Chuyển sai trợ lý | Tỷ lệ sai / tự chuyển | Hỏi lại |
|---|---:|---:|---:|---:|---:|
| MNB | 0,61 | 1.167 | 24 | 2,06% | 334 (22,25%) |
| **MNB** | **0,62** | **1.155** | **23** | **1,99%** | **346 (23,05%)** |
| MNB | 0,63 | 1.147 | 22 | 1,92% | 354 (23,58%) |
| SVM từ đơn | 0,47 | 1.337 | 27 | 2,02% | 164 (10,93%) |
| **SVM từ đơn** | **0,48** | **1.331** | **26** | **1,95%** | **170 (11,33%)** |
| SVM từ đơn | 0,49 | 1.323 | 26 | 1,97% | 178 (11,86%) |
| Random Forest | 0,27 | 1.267 | 27 | 2,13% | 234 (15,59%) |
| **Random Forest** | **0,28** | **1.253** | **25** | **1,995%** | **248 (16,52%)** |
| Random Forest | 0,29 | 1.236 | 22 | 1,78% | 265 (17,65%) |

### Vì sao mỗi thuật toán chọn ra một ngưỡng khác nhau?

Ở cả ba mô hình, ngưỡng liền trước (`0,61` với MNB, `0,47` với SVM và `0,27` với Random Forest) đều có tỷ lệ chuyển sai vượt 2%. Các ngưỡng **`0,62`**, **`0,48`** và **`0,28`** là **ngưỡng nhỏ nhất đầu tiên** trên lưới 100 điểm đạt mục tiêu ≤ 2%, giúp hệ thống giữ tỷ lệ tự chuyển cao nhất và làm phiền khách hàng ít nhất. Nếu tiếp tục nâng ngưỡng (chẳng hạn SVM từ `0,48` lên `0,49`), số câu phải hỏi lại tăng thêm 8 câu nhưng số câu chuyển sai vẫn là 26, thậm chí tỷ lệ sai nhích lên 1,97% vì mẫu số tự chuyển giảm.

Ba ngưỡng chênh lệch rõ rệt dù dùng chung một quy tắc chọn là do **thang độ tin cậy** và **tỷ lệ lỗi ban đầu** của từng thuật toán khác nhau:

- **Random Forest (`0,28`):** Độ tin cậy là trung bình phiếu bầu trực tiếp từ 300 cây quyết định trên 77 lớp (không hiệu chỉnh sigmoid). Khi có tới 77 ý định, xác suất thường phân tán sang nhiều ý định gần nghĩa nên điểm cao nhất của mỗi câu nhìn chung thấp. Chỉ cần cắt từ `0,28`, tỷ lệ chuyển sai trên validation đã giảm từ **5,93%** (89/1.501 câu khi luôn chuyển) xuống **1,995%** (25/1.253 câu), đổi lại hỏi lại 248 câu (16,52%).
- **SVM từ đơn (`0,48`):** `LinearSVC` được hiệu chỉnh xác suất sigmoid qua kiểm định chéo 5 phần, đồng thời có chất lượng dự đoán gốc tốt nhất (luôn chuyển chỉ sai **4,60%** — 69/1.501 câu) và phân tách tốt giữa câu chắc chắn với câu mơ hồ. Nhờ vậy, SVM đạt mục tiêu tại `0,48` mà chỉ cần hỏi lại 170 câu (11,33%) — thấp nhất trong ba mô hình.
- **Multinomial Naive Bayes (`0,62`):** Cũng dùng hiệu chỉnh sigmoid 5 phần, nhưng có tỷ lệ sai gốc cao nhất (**7,93%** — 119/1.501 câu khi luôn chuyển) và nhiều câu dự đoán sai vẫn nhận điểm tin cậy khá cao. Do đó, hệ thống phải đẩy ngưỡng lên tới `0,62` và chấp nhận hỏi lại 346 câu (23,05%) mới kéo được tỷ lệ chuyển sai xuống **1,99%** (23/1.155 câu).

Vì mỗi thuật toán có thang xác suất riêng, **không thể so sánh độ lớn của con số ngưỡng** (`0,28` so với `0,48` hay `0,62`) để kết luận mô hình nào thận trọng hơn. Hiệu quả điều phối thực tế được đánh giá bằng số câu tự chuyển, tỷ lệ hỏi lại và tỷ lệ chuyển sai trên tập test ở Bảng 3.

## 3. Kết quả của ba mô hình cuối trên tập test

**Bảng 3.** Cả ba bộ điều phối đều đã học trên 10.003 câu và được đánh giá trên cùng 3.080 câu test. Hai cột Accuracy và Macro-F1 đo nhận diện ý định. Các cột còn lại đo quyết định điều phối ở ngưỡng đã chọn trên validation.

| Mô hình cuối | Ngưỡng | Accuracy test | Macro-F1 test | Tự chuyển | Chuyển sai / tự chuyển | Hỏi lại / tổng số câu |
|---|---:|---:|---:|---:|---:|---:|
| MNB | 0,62 | 83,83% | 83,90% | 2.465 | 59 / 2.465 (2,39%) | 615 / 3.080 (19,97%) |
| SVM từ đơn | 0,48 | **90,13%** | **90,14%** | **2.760** | 37 / 2.760 (1,34%) | **320 / 3.080 (10,39%)** |
| Random Forest | 0,28 | 87,31% | 87,28% | 2.630 | **33 / 2.630 (1,25%)** | 450 / 3.080 (14,61%) |

**SVM** nhận diện ý định tốt nhất và tự chuyển được nhiều câu nhất. Nếu luôn chuyển tiếp, SVM chuyển sai 114/3.080 câu (3,70%). Ở ngưỡng 0,48, số câu chuyển sai giảm còn 37 và 320 câu cần hỏi lại. **Random Forest** chuyển sai ít hơn SVM 4 câu nhưng hỏi lại thêm 130 câu. **MNB** hỏi lại nhiều nhất và tỷ lệ sai trong số tự chuyển trên test đạt 2,39%, vượt mục tiêu dùng khi chọn ngưỡng.

## Phụ lục. Macro-F1 validation của cả 28 cấu hình

Tất cả điểm dưới đây được đo trên 1.501 câu validation ở bước chọn cấu hình, cùng giai đoạn với Bảng 1.

**MNB — 8 cấu hình.** Hai cách tách từ đều bỏ từ dừng.

| Đặc trưng TF-IDF | α = 0,03 | α = 0,1 | α = 0,3 | α = 1 |
|---|---:|---:|---:|---:|
| Từ đơn | 80,79% | 81,07% | 79,09% | 75,46% |
| Từ đơn + cụm 2 từ | 82,20% | 81,70% | 80,29% | 75,92% |

**SVM tuyến tính — 12 cấu hình.**

| Đặc trưng TF-IDF | Xử lý từ dừng | C = 0,3 | C = 1 | C = 3 |
|---|---|---:|---:|---:|
| Từ đơn | Bỏ từ dừng | 84,10% | 86,23% | 85,29% |
| Từ đơn | Giữ từ dừng | 88,63% | 89,44% | 88,66% |
| Từ đơn + cụm 2 từ | Bỏ từ dừng | 83,93% | 85,40% | 84,97% |
| Từ đơn + cụm 2 từ | Giữ từ dừng | 88,30% | 89,28% | 88,63% |

**Random Forest — 8 cấu hình.**

| Số cây | Mẫu tối thiểu mỗi lá | Accuracy giữ từ dừng | Accuracy bỏ từ dừng | Macro-F1 giữ từ dừng | Macro-F1 bỏ từ dừng |
|---:|---:|---:|---:|---:|---:|
| 100 | 1 | 85,34% | 84,21% | 85,46% | 83,95% |
| 100 | 2 | 82,28% | 78,81% | 82,16% | 78,07% |
| 300 | 1 | 85,88% | 84,14% | 85,88% | 83,97% |
| 300 | 2 | 82,94% | 79,08% | 82,64% | 78,49% |

Giữ từ dừng cho Macro-F1 validation cao hơn ở cả bốn cặp. Với 300 cây và tối thiểu 1 mẫu mỗi lá, giữ từ dừng đạt **85,88%**, bỏ từ dừng đạt **83,97%**, chênh **1,91 điểm phần trăm**. Bộ điều phối cuối dùng cấu hình giữ từ dừng này và ngưỡng 0,28.

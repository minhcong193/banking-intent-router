# Làm sạch và tiền xử lý dữ liệu BANKING77

## 1. Tiếp nhận và kiểm tra dữ liệu

Dự án dùng bộ dữ liệu BANKING77 của PolyAI, gồm **77 nhãn ý định**. Hai tệp gốc là `train.csv` và `test.csv` trong thư mục `banking_data` của kho GitHub PolyAI-LDN/task-specific-datasets. Bản dùng trong dự án nằm ở thư mục `data/raw`. Mỗi dòng gồm câu hỏi tiếng Anh (`text`) và nhãn ý định (`category`). Hàm `load_raw` đọc CSV bằng pandas, đổi tên `category` thành `intent` và chọn hai cột `text`, `intent`.

Khi rà soát 10.003 câu train và 3.080 câu test, cả hai tệp đều đủ nội dung và nhãn cho từng dòng. Có 6 câu xuất hiện ở cả hai tập nếu so sánh sau khi chuyển chữ thường và bỏ khoảng trắng đầu cuối. Quy trình thực nghiệm dùng các mẫu và nhãn gốc, kể cả các câu trùng này. Với bảng ánh xạ ý định sang trợ lý, chương trình kiểm tra đủ bốn cột intent, intent_vi, agent và agent_vi, mỗi ý định xuất hiện một lần và tập nhãn khớp với dữ liệu train.

## 2. Rà soát chất lượng nhãn

Qua rà soát một số mẫu, có những nhãn gốc lệch với ý định thể hiện trong câu hỏi. Bốn ví dụ dưới đây minh họa vấn đề. Nhãn đề xuất dựa trên nội dung câu và dùng để thảo luận trong báo cáo.

| Câu hỏi gốc | Nhãn gốc | Nhãn đề xuất | Căn cứ |
| --- | --- | --- | --- |
| `WHAT CAN I DO AFTER THE CARD MISSING` | `activate_my_card` | `lost_or_stolen_card` | Khách hỏi cần làm gì khi mất thẻ. (Tập test, dòng 2858). |
| `Where do I find the exchange rate?` | `exchange_charge` | `exchange_rate` | Khách hỏi xem tỷ giá ở đâu. (Tập test, dòng 2769). |
| `how many transactions can i make with a disposable card` | `get_disposable_virtual_card` | `disposable_card_limits` | Khách hỏi giới hạn số giao dịch của thẻ dùng một lần. (Tập test, dòng 2643). |
| `Card payment has be declined.` | `reverted_card_payment?` | `declined_card_payment` | Dù câu có lỗi ngữ pháp, từ “declined” cho thấy thanh toán đã bị từ chối. (Tập train, dòng 6810). |

Các chỉ số thực nghiệm được tính theo nhãn gốc. Bốn trường hợp trên minh họa những điểm cần lưu ý khi diễn giải lỗi dự đoán. Việc ước lượng tỷ lệ sai nhãn cho toàn bộ dữ liệu cần một đợt rà soát riêng.

## 3. Chia tập trước khi học từ vựng

Dự án tách 15% tập train gốc để làm validation theo tỷ lệ của từng nhãn. Seed 42 cố định việc chọn các câu cụ thể khi chạy lại với cùng dữ liệu và thứ tự dòng. Kết quả có **8.502 câu train** để học và **1.501 câu validation** để chọn cấu hình. **3.080 câu test** thuộc tập chính thức, với 40 câu cho mỗi nhãn, được dùng để đánh giá. Trong mỗi lần huấn luyện, TF-IDF học từ vựng và trọng số IDF từ phần train tương ứng. Validation, test và câu khách hàng nhập vào đều dùng bộ biến đổi đã học.

Ví dụ với 12 câu gồm 6 câu nhãn A và 6 câu nhãn B khi lấy 1/3 làm validation, phân tầng lấy 2 câu mỗi nhãn. Với cùng thứ tự A1–A6 rồi B1–B6, seed 42 chọn A4, A5, B5 và B6 cho validation. Seed 7 chọn A2, A5, B1 và B2.

## 4. Chuẩn hóa văn bản

Hàm `normalize` thực hiện lần lượt các phép biến đổi sau trước khi tách từ.

| Bước | Xử lý | Ví dụ |
|---|---|---|
| 1 | Chuẩn hóa Unicode NFKC, chuyển về chữ thường và thống nhất dấu nháy | `CAN’T` → `can't` |
| 2 | Mở rộng các dạng rút gọn được khai báo | `can't` → `can not`, `won't` → `will not`, `I'm` → `i am` sau bước 1 |
| 3 | Thay £, $, €, ¥ bằng `currency`, thay chuỗi số bằng `number` | `£20` → `currency number` |
| 4 | Gộp khoảng trắng và bỏ khoảng trắng đầu cuối | `my   card` → `my card` |

Ví dụ trong mã nguồn, câu `I can't use my £20 card!!` trở thành `i can not use my currency number card!!`. Hai dấu chấm than vẫn xuất hiện trong chuỗi chuẩn hóa. Bộ tách từ của TF-IDF sẽ bỏ qua chúng ở bước kế tiếp.

## 5. Tách từ, xử lý từ dừng và tạo cụm hai từ

`TfidfVectorizer` tách câu theo quy tắc mặc định của scikit-learn, lấy các chuỗi ký tự từ dài ít nhất hai ký tự. Ví dụ, `i` đứng riêng và dấu câu không tạo thành đặc trưng. Tiếp theo, tùy cấu hình, bộ biến đổi giữ các token hoặc lọc từ dừng. Danh sách lọc lấy từ bộ từ dừng tiếng Anh của scikit-learn và chừa lại các từ phủ định như `no`, `not`, `never` cùng các từ để hỏi như `how`, `why`, `where`.

Bảng sau minh họa bốn cấu hình với cùng đầu vào **“My card is not working!”**. Một *unigram* là một token. Một *bigram* là cặp token kế tiếp nhau trong chuỗi sau bước lọc từ dừng.

| Từ dừng | Đặc trưng từ đơn | Đặc trưng bổ sung khi bật cụm hai từ |
|---|---|---|
| Giữ | `my`, `card`, `is`, `not`, `working` | `my card`, `card is`, `is not`, `not working` |
| Bỏ | `card`, `not`, `working` | `card not`, `not working` |

Với `ngram_range=(1,1)`, bộ biến đổi lấy cột từ đơn. Với `ngram_range=(1,2)`, bộ biến đổi lấy cả hai cột đặc trưng. Cụm `card not` xuất hiện ở hàng thứ hai vì sau khi lọc `is`, hai token `card` và `not` đứng liền nhau.

## 6. Chuyển thành vector TF-IDF và chọn cấu hình

Mỗi câu được biểu diễn bằng vector thưa kích thước **1 × N**, với N là số đặc trưng trong từ vựng của cấu hình đang xét. Mỗi từ đơn hoặc cụm hai từ có một cột riêng. Vectorizer bật `sublinear_tf=True`, nên đặc trưng xuất hiện k lần (k ≥ 1) có thành phần tần suất bằng 1 + ln(k). Thành phần này được nhân với IDF học từ tập train, sau đó vector được chuẩn hóa L2. Với M câu train và d câu trong số đó chứa đặc trưng đang xét, IDF làm trơn mặc định là ln((1 + M)/(1 + d)) + 1. Chuẩn hóa L2 chia các trọng số cho độ dài Euclid của vector nếu vector có ít nhất một trọng số khác 0.

| Mô hình | Đặc trưng và cấu hình được thử trên validation | Cấu hình được chọn |
|---|---|---|
| Multinomial Naive Bayes | 8 cấu hình kết hợp 2 cách tách từ với 4 giá trị α, đều bỏ từ dừng | Từ đơn + cụm hai từ, bỏ từ dừng, Macro-F1 validation **0,8220** |
| SVM tuyến tính | 12 cấu hình kết hợp 2 cách tách từ, 2 chế độ từ dừng và 3 giá trị C | Từ đơn, giữ từ dừng, Macro-F1 validation **0,8944** |
| Random Forest | 8 cấu hình dùng n-gram của SVM tốt nhất. Thử giữ và bỏ từ dừng với từng tổ hợp 100 hoặc 300 cây, mỗi lá tối thiểu 1 hoặc 2 mẫu | Từ đơn, giữ từ dừng, 300 cây và tối thiểu 1 mẫu/lá, Macro-F1 validation **0,8588** |

Với Random Forest, bỏ từ dừng làm số đặc trưng TF-IDF từ đơn giảm từ **2.143 xuống 1.937** trên tập train. Cả bốn cặp có cùng số cây và kích thước lá đều đạt Macro-F1 validation cao hơn khi giữ từ dừng. Vì vậy, bước tiền xử lý của Random Forest khi triển khai giữ lại các từ này.

Ở cùng cấu hình SVM từ đơn và `C=1`, giữ từ dừng đạt Macro-F1 validation **0,8944**, còn bỏ từ dừng đạt **0,8623**. Vì vậy, pipeline SVM được chọn để điều phối dùng từ đơn và giữ từ dừng tiếng Anh.

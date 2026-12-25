# Báo cáo thực nghiệm Multinomial Naive Bayes trên BANKING77

## 1. Mục tiêu và lý do chọn mô hình

BANKING77 của PolyAI gồm các câu hỏi tiếng Anh được gán vào **77 ý định ngân hàng**. Thí nghiệm E1 dùng **Multinomial Naive Bayes (MNB)** làm mô hình cơ sở. Để dự đoán một câu mới, mô hình kết hợp hai thông tin. Thứ nhất là mỗi nhãn phổ biến đến mức nào trong tập train. Thứ hai là những từ trong câu phù hợp với từng nhãn đến mức nào.

Naive Bayes là một họ mô hình phân loại dựa trên định lý Bayes. Chữ *naive* chỉ giả định rằng các đặc trưng độc lập với nhau khi đã biết nhãn. Các biến thể thường gặp dùng các dạng đầu vào sau.

| Biến thể | Dạng đầu vào | Ví dụ |
|---|---|---|
| Bernoulli NB | Đặc trưng nhị phân | Từ `lost` có xuất hiện hay không |
| Multinomial NB | Số đếm hoặc trọng số không âm | Số lần xuất hiện hoặc trọng số TF-IDF của `lost` |
| Gaussian NB | Giá trị liên tục được giả định có phân phối chuẩn trong mỗi nhãn | Một đặc trưng số đã được kiểm tra xem có phù hợp với giả định này hay không |

MNB phù hợp với cách dự án biểu diễn câu hỏi vì **TF-IDF tạo ra các trọng số không âm**, và nhiều ý định có dấu hiệu từ vựng rõ. Chẳng hạn, `lost` và `card` gợi ý báo mất thẻ, còn `exchange rate` gợi ý câu hỏi về tỷ giá. Scikit-learn cho phép `MultinomialNB` dùng trọng số TF-IDF trực tiếp. Trong họ Naive Bayes, E1 chỉ thử MNB.

## 2. Dữ liệu đưa vào MNB

Dự án tách 15% tập train gốc theo tỷ lệ nhãn với seed 42. Kết quả là **8.502 câu train** để học tham số và **1.501 câu validation** để chọn cấu hình. **3.080 câu test chính thức** được dùng để đánh giá cấu hình đã chọn.

Pipeline thực hiện ba bước trước khi gọi `MultinomialNB.fit`.

1. **Chuẩn hóa câu.** Chuẩn hóa Unicode NFKC, chuyển về chữ thường, thống nhất dấu nháy và khoảng trắng, mở rộng dạng rút gọn như `can't` thành `can not`, rồi thay số và ký hiệu tiền bằng `number` và `currency`.
2. **Tạo đặc trưng.** Cả tám cấu hình E1 đều bỏ từ dừng, nhưng giữ các từ như `not`, `why` và `where`. Với chuỗi `card not working`, cấu hình từ đơn tạo `card`, `not` và `working`. Cấu hình từ đơn kết hợp cụm hai từ có thêm `card not` và `not working`.
3. **Tính TF-IDF.** Bộ biến đổi học từ vựng và IDF trên tập train. Với đặc trưng xuất hiện $k$ lần trong câu ($k\geq1$), thành phần tần suất là $1+\ln k$ do dự án bật `sublinear_tf=True`. Bộ biến đổi nhân giá trị này với IDF rồi chuẩn hóa L2. Validation, test và câu mới đều dùng bộ biến đổi đã học.

## 3. MNB huấn luyện và dự đoán như thế nào?

Gọi $N$ là số đặc trưng trong từ vựng. Một câu có $N$ cột TF-IDF. Sau khi cộng trọng số các câu theo nhãn, MNB thu được một bảng có **77 hàng nhãn và $N$ cột đặc trưng**.

| Ma trận hoặc vector | Kích thước trong E1 | Ý nghĩa |
|---|---:|---|
| $X$ | $8502\times N$ | TF-IDF đầu vào. Mỗi hàng là một câu train, mỗi cột là một đặc trưng |
| $Y$ | $8502\times77$ | Ma trận chỉ báo nhãn. Mỗi hàng có số 1 ở cột nhãn của câu đó và số 0 ở các cột còn lại |
| `class_count_` | $77$ phần tử | Số câu của từng nhãn, tính bằng tổng từng cột của $Y$ |
| `feature_count_` | $77\times N$ | Tổng trọng số TF-IDF của mỗi đặc trưng trong từng nhãn, tính bằng $Y^\mathsf{T}X$ |
| `class_log_prior_` | $77$ phần tử | Log tự nhiên của tỷ lệ câu train thuộc từng nhãn |
| `feature_log_prob_` | $77\times N$ | Log tự nhiên của các giá trị trong `feature_count_` sau khi làm trơn và chuẩn hóa từng hàng |
| $x$ | $1\times N$ | Vector TF-IDF của câu mới, dùng cùng thứ tự cột với $X$ |
| `scores` | $1\times77$ | Điểm log của 77 nhãn cho câu mới |

### Ví dụ tính tay với hai nhãn

Dùng hai nhãn **Mất thẻ** và **Hoàn tiền** theo thứ tự đó. Bảng dưới đây giả định ba câu đã được chuyển sang TF-IDF. Ta dùng $\alpha=0{,}03$ như trong cấu hình tốt nhất của dự án.

| Câu | `lost` | `card` | `refund` | Nhãn |
|---|---:|---:|---:|---|
| 1 | 0,6 | 0,8 | 0 | Mất thẻ |
| 2 | 0,8 | 0,6 | 0 | Mất thẻ |
| 3 | 0 | 0,6 | 0,8 | Hoàn tiền |

**Bước 1. Đếm số câu của mỗi nhãn.** Ba hàng của $Y$ lần lượt là $(1,0)$, $(1,0)$ và $(0,1)$. Cộng các hàng cho `class_count_` bằng $(2,1)$. Chia cho tổng 3 câu được xác suất tiên nghiệm $2/3$ và $1/3$. Lấy log tự nhiên cho `class_log_prior_` xấp xỉ $(-0{,}4055,\ -1{,}0986)$.

**Bước 2. Cộng TF-IDF theo nhãn.** Với nhãn Mất thẻ, cộng câu 1 và câu 2 theo từng cột. Chẳng hạn, tổng ở cột `lost` là $0{,}6+0{,}8=1{,}4$. Với nhãn Hoàn tiền, lấy riêng hàng của câu 3. Đây là phép nhân $Y^\mathsf{T}X$.

| `feature_count_` | `lost` | `card` | `refund` |
|---|---:|---:|---:|
| Mất thẻ | 1,4 | 1,4 | 0 |
| Hoàn tiền | 0 | 0,6 | 0,8 |

**Bước 3. Làm trơn rồi lấy log.** Cộng $\alpha$ vào từng ô và chia cho tổng mới của hàng. Hàng Mất thẻ có tổng mới $2{,}89$, nên ô `lost` lưu $\ln(1{,}43/2{,}89)\approx-0{,}7036$. Hàng Hoàn tiền có tổng mới $1{,}49$. Nhờ làm trơn, ô vốn bằng 0 vẫn có giá trị dương trước khi lấy log. Đến đây, mô hình đã có đủ tham số để dự đoán.

| `feature_log_prob_` | `lost` | `card` | `refund` |
|---|---:|---:|---:|
| Mất thẻ | −0,7036 | −0,7036 | −4,5678 |
| Hoàn tiền | −3,9053 | −0,8608 | −0,5851 |

**Bước 4. Tính điểm cho câu mới.** Giả sử câu mới có vector $x=(0{,}6,\ 0{,}8,\ 0)$. Với mỗi nhãn, lấy trọng số của từng cột trong $x$ nhân với ô cùng cột trong hàng của nhãn. Cộng các tích rồi cộng log xác suất tiên nghiệm của nhãn đó.

| Nhãn | Phép tính minh họa với số đã làm tròn | Điểm từ tham số đầy đủ |
|---|---|---:|
| Mất thẻ | $0{,}6(-0{,}7036)+0{,}8(-0{,}7036)-0{,}4055$ | −1,3905 |
| Hoàn tiền | $0{,}6(-3{,}9053)+0{,}8(-0{,}8608)-1{,}0986$ | −4,1305 |

Cột `refund` có TF-IDF bằng 0 trong câu mới nên đóng góp bằng 0 cho cả hai nhãn. **Mất thẻ** có điểm cao hơn nên được chọn. Trong mã, phép tính tương ứng là `x @ mnb.feature_log_prob_.T + mnb.class_log_prior_`. Chuyển vị `feature_log_prob_` để nhân ma trận $1\times N$ với $N\times77$ và thu được $1\times77$ điểm.

## 4. Kết quả thực nghiệm

E1 thử hai cách tạo đặc trưng và bốn giá trị $\alpha$, tổng cộng **8 cấu hình**. Accuracy là tỷ lệ câu dự đoán đúng. Macro-F1 tính F1 riêng cho từng ý định rồi lấy trung bình, nên mỗi ý định có trọng số như nhau.

| Đặc trưng | $\alpha$ | Accuracy validation | Macro-F1 validation |
|---|---:|---:|---:|
| Từ đơn | 0,03 | 81,55% | 80,79% |
| Từ đơn | 0,10 | 82,01% | **81,07%** |
| Từ đơn | 0,30 | 80,68% | 79,09% |
| Từ đơn | 1,00 | 78,41% | 75,46% |
| Từ đơn + cụm hai từ | 0,03 | 82,94% | **82,20%** |
| Từ đơn + cụm hai từ | 0,10 | 82,41% | 81,70% |
| Từ đơn + cụm hai từ | 0,30 | 81,48% | 80,29% |
| Từ đơn + cụm hai từ | 1,00 | 78,88% | 75,92% |

Cấu hình **từ đơn + cụm hai từ, bỏ từ dừng, $\alpha=0{,}03$** có Macro-F1 validation cao nhất. So với cấu hình từ đơn tốt nhất, nó cao hơn **1,13 điểm phần trăm**. Khi đánh giá trên 3.080 câu test, cấu hình đã chọn đạt **81,95% accuracy** và **81,84% Macro-F1**. Với mô hình học trên 8.502 câu, trung vị thời gian dự đoán là **7,6299 ms/câu**, đo trên 200 câu test và tính cả bước TF-IDF. Trên cùng tập validation, MNB đạt **82,20% Macro-F1**, thấp hơn cấu hình Random Forest tốt nhất (giữ từ dừng, 300 cây, tối thiểu 1 mẫu mỗi lá) **3,68 điểm phần trăm**.

Nếu chỉ xét các cấu hình bỏ từ dừng, Macro-F1 validation cao nhất của MNB là **82,20%**, còn của Random Forest là **83,97%** (300 cây, tối thiểu 1 mẫu mỗi lá). MNB dùng thêm cụm hai từ, trong khi Random Forest dùng từ đơn.

### MNB sau khi hiệu chỉnh và huấn luyện lại

Bộ MNB cuối dùng xác suất hiệu chỉnh sigmoid, học trên 10.003 câu và giữ ngưỡng **0,62** đã chọn trên validation. Trên toàn bộ 3.080 câu test, bộ này đạt **83,83% accuracy** và **83,90% Macro-F1** về ý định. Hệ thống tự chuyển 2.465 câu, trong đó có 59 câu sai trợ lý (**2,39%**), và hỏi lại 615 câu (**19,97%**).

## 5. Ưu và nhược điểm của MNB

| Ưu điểm | Nhược điểm |
|---|---|
| **Huấn luyện đơn giản.** Mô hình tính tham số từ số mẫu và tổng trọng số theo nhãn, phù hợp với vector văn bản có nhiều ô bằng 0. | **Dễ cộng lặp tín hiệu.** Chẳng hạn, `working` và `not working` cùng xuất hiện và có thể mang thông tin chồng lấp. MNB vẫn cộng đóng góp của cả hai. |
| **Dễ giải thích dự đoán.** Có thể xem từng từ đóng góp bao nhiêu điểm cho từng nhãn. | **Phụ thuộc đặc trưng đầu vào.** Từ đơn bỏ qua thứ tự. Cụm hai từ chỉ biểu diễn được thứ tự cục bộ. Từ ngoài từ vựng không góp điểm. |
| **Làm trơn cho đặc trưng hiếm.** Một đặc trưng có trong từ vựng vẫn có thể đóng góp cho nhãn dù vắng mặt trong các câu train của nhãn đó. | **Nhạy với mức làm trơn.** Với từ đơn + cụm hai từ, tăng $\alpha$ từ 0,03 lên 1,00 làm Macro-F1 validation giảm từ 82,20% xuống 75,92% trong E1. |

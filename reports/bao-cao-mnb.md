# Multinomial Naive Bayes trong bài toán nhận diện 77 ý định ngân hàng

Trong thí nghiệm E1, Multinomial Naive Bayes (MNB) phân loại câu hỏi tiếng Anh vào một trong 77 ý định của BANKING77. Cấu hình tốt nhất dùng TF-IDF từ đơn kết hợp cụm hai từ, bỏ từ dừng và đặt $\alpha=0{,}03$. Trên 3.080 câu test, mô hình đạt **81,95% accuracy** và **81,84% Macro-F1**. [Bảng kết quả thực nghiệm](model_comparison.csv)

## 1. Vì sao dùng Multinomial Naive Bayes?

Dự án chọn MNB làm mô hình cơ sở để đánh giá các phương pháp phân loại tiếp theo. Căn cứ kỹ thuật cho lựa chọn này nằm ở cách biểu diễn câu hỏi. Bộ TF-IDF tạo ra một vector thưa có các trọng số không âm. MNB có thể cộng trực tiếp các trọng số đó theo nhãn để ước lượng mức độ gắn kết giữa đặc trưng và ý định. Nhờ vậy, mô hình tận dụng được cả việc một từ xuất hiện lẫn trọng số của từ đó trong câu. Trong họ Naive Bayes, mã nguồn chỉ đăng ký lớp **MultinomialNB**. Tám cấu hình E1 đều là biến thể của MNB, nên kết quả chỉ cho phép so sánh cách tạo đặc trưng và mức làm trơn của MNB. [Khai báo mô hình](../banking_router/models.py) · [Thiết kế E1](../banking_router/experiments.py)

## 2. Chuẩn bị dữ liệu và đặc trưng

Từ 10.003 câu train gốc, dự án chia phân tầng theo nhãn với seed 42, lấy **8.502 câu để huấn luyện** và **1.501 câu để chọn cấu hình**. Tập test chính thức gồm **3.080 câu**. Mỗi lần huấn luyện, pipeline học từ vựng và trọng số IDF trên 8.502 câu train rồi dùng bộ biến đổi đó cho validation và test. [Mã chia dữ liệu](../banking_router/data.py) · [Cấu hình](../banking_router/config.py)

Văn bản được chuẩn hóa Unicode NFKC, chuyển về chữ thường, thống nhất dấu nháy, mở rộng một số dạng rút gọn, thay ký hiệu tiền bằng `currency`, thay số bằng `number` và gộp khoảng trắng. Cả tám cấu hình MNB đều bỏ từ dừng theo danh sách của dự án nhưng giữ các từ phủ định như `not` và từ để hỏi như `why`. Bộ tạo đặc trưng dùng `sublinear_tf=True`, nghĩa là với đặc trưng xuất hiện $k>0$ lần, thành phần tần suất là $1+\ln k$. [Chuẩn hóa văn bản](../banking_router/text.py) · [Pipeline TF-IDF](../banking_router/models.py)

Hai cách biểu diễn được thử là từ đơn và từ đơn kết hợp cụm hai từ liên tiếp. Chẳng hạn, với chuỗi `card not working`, cấu hình thứ hai tạo các đặc trưng `card`, `not`, `working`, `card not` và `not working`. Nhờ đó, mô hình có thể học trọng số riêng cho cụm phủ định `not working`.

## 3. MNB học gì trong quá trình huấn luyện?

Gọi $N$ là số đặc trưng trong từ vựng của cấu hình đang xét. Một câu được biểu diễn bằng vector hàng $1\times N$. Tập train tạo thành ma trận $X$ kích thước $8502\times N$. Mỗi cột luôn tương ứng với cùng một từ hoặc cụm từ. Khi gọi `fit`, MNB thực hiện các phép tính sau.

1. **Đếm số câu của mỗi ý định.** Nếu có $n_c$ câu thuộc nhãn $c$, mô hình ước lượng xác suất tiên nghiệm $\pi_c=n_c/8502$. Đây là mức phổ biến của nhãn trước khi xét nội dung câu mới.
2. **Cộng trọng số TF-IDF theo nhãn.** Với đặc trưng $j$, mô hình tính $A_{cj}=\sum_{i:y_i=c}X_{ij}$. Ví dụ, ô ứng với nhãn báo mất thẻ và từ `lost` là tổng trọng số TF-IDF của `lost` trên tất cả câu train mang nhãn báo mất thẻ. Bảng `feature_count_` thu được có kích thước $77\times N$.
3. **Làm trơn và chuẩn hóa từng hàng.** Mô hình tính $\theta_{cj}=(A_{cj}+\alpha)/(\sum_{k=1}^{N}A_{ck}+N\alpha)$. Nhờ cộng $\alpha$, đặc trưng đã có trong từ vựng nhưng chưa xuất hiện ở một nhãn vẫn nhận giá trị dương cho nhãn đó. Mô hình lưu $\log\theta_{cj}$ trong `feature_log_prob_` và $\log\pi_c$ trong `class_log_prior_`.

Khi dự đoán một câu mới có vector TF-IDF $x$, MNB tính 77 điểm bằng phép nhân dưới đây. Cột có điểm cao nhất xác định nhãn dự đoán.

```python
scores = x @ mnb.feature_log_prob_.T + mnb.class_log_prior_
# (1 × N) @ (N × 77) cho kết quả (1 × 77)
```

Giả định “naive” nằm ở việc mô hình kết hợp đóng góp của các đặc trưng như thể chúng độc lập khi đã biết nhãn. Công thức trên thể hiện trực tiếp điều đó qua phép cộng các đóng góp trên thang log. [Pipeline gọi bộ phân loại](../banking_router/models.py) · [Cách tính trong lớp MultinomialNB của môi trường dự án](../.venv/Lib/site-packages/sklearn/naive_bayes.py#L922)

## 4. Kết quả tám cấu hình

Mỗi ô trong bảng là **Macro-F1 trên validation**, tức trung bình F1 của 77 ý định với trọng số bằng nhau. Mỗi cấu hình được huấn luyện trên cùng tập train. Hàm `best_of` chọn cấu hình có Macro-F1 validation cao nhất. [Mã tính chỉ số](../banking_router/metrics.py) · [Kết quả từng cấu hình](grid_search.csv)

| Mức làm trơn $\alpha$ | Từ đơn | Từ đơn + cụm hai từ |
|---:|---:|---:|
| 0,03 | 0,8079 | **0,8220** |
| 0,10 | **0,8107** | 0,8170 |
| 0,30 | 0,7909 | 0,8029 |
| 1,00 | 0,7546 | 0,7592 |

Ở cả bốn mức làm trơn, thêm cụm hai từ đều cải thiện Macro-F1 trên tập validation này. So sánh cấu hình tốt nhất của mỗi cột, điểm tăng từ **0,8107 lên 0,8220**, tương ứng **1,13 điểm phần trăm**. Mức làm trơn tốt nhất phụ thuộc cách biểu diễn, với $\alpha=0{,}10$ cho từ đơn và $\alpha=0{,}03$ cho từ đơn kết hợp cụm hai từ.

| Chỉ số của cấu hình MNB được chọn | Validation | Test |
|---|---:|---:|
| Accuracy | 82,94% | 81,95% |
| Macro-F1 | 82,20% | 81,84% |

Các kết quả trên thuộc về MNB huấn luyện trên 8.502 câu. Trong lần chạy được báo cáo, trung vị thời gian dự đoán là **4,8914 ms/câu**. Mã đo 200 lần gọi `pipeline.predict`, mỗi lần trên một câu test, nên thời gian bao gồm cả bước TF-IDF. [Bảng so sánh](model_comparison.csv) · [Mã đo thời gian](../banking_router/experiments.py)

## 5. Ưu điểm, hạn chế và vai trò trong hệ thống

- **Ưu điểm.** Các tham số được ước lượng trực tiếp từ số câu và tổng trọng số theo nhãn. Có thể giải thích chênh lệch điểm giữa hai nhãn bằng xác suất tiên nghiệm và đóng góp của từng đặc trưng trong câu. Việc thêm cụm hai từ giúp khai thác ngữ cảnh cục bộ và đã cải thiện điểm validation trong cả bốn phép so sánh ở E1.
- **Hạn chế.** Các từ và cụm từ có thể cùng mang một tín hiệu, chẳng hạn `working` và `not working`. MNB cộng đóng góp của cả hai theo giả định độc lập có điều kiện. Đặc trưng dài nhất trong E1 gồm hai từ, nên mô hình chỉ biểu diễn trực tiếp thứ tự từ trong phạm vi đó. E1 cũng cố định chế độ bỏ từ dừng, vì vậy ảnh hưởng của việc giữ từ dừng đối với riêng MNB vẫn chưa được đo.
- **Quyết định cuối cùng.** MNB tốt nhất đạt Macro-F1 validation **0,8220**. SVM tuyến tính dùng từ đơn, giữ từ dừng và `C=1` đạt **0,8944**, cao hơn **7,24 điểm phần trăm** theo tiêu chí chọn của dự án. Vì vậy MNB giữ vai trò mô hình cơ sở. Ngưỡng điều phối **0,48** và kết quả sau bước hiệu chỉnh xác suất E4 thuộc về mô hình SVM cuối cùng. [Mã chọn mô hình](../banking_router/experiments.py) · [Bảng kết quả](model_comparison.csv)

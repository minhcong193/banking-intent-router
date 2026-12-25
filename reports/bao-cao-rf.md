# Báo cáo thực nghiệm Random Forest trên BANKING77

## 1. Mục tiêu và lý do thử nghiệm Random Forest

Trong thí nghiệm **E3**, dự án so sánh **Random Forest** (*Rừng ngẫu nhiên*, dùng lớp `RandomForestClassifier` của `scikit-learn`) với Multinomial Naive Bayes (E1) và SVM tuyến tính (E2).

Nếu SVM tuyến tính phân loại bằng cách cộng tuyến tính trọng số của từng từ, thì **Random Forest** đại diện cho một hướng tiếp cận hoàn toàn khác: **mô hình phi tuyến dựa trên tập hợp nhiều cây quyết định** (*ensemble learning*). Việc thử nghiệm Random Forest giúp trả lời hai câu hỏi thực tế cho bài toán điều phối 77 ý định:

- Một mô hình cây phi tuyến mạnh trên dữ liệu bảng có cải thiện độ chính xác so với mô hình tuyến tính trên dữ liệu văn bản TF-IDF thưa hay không?
- Chi phí **thời gian dự đoán từng câu** (*latency*) thay đổi ra sao khi hệ thống phải phản hồi khách hàng theo thời gian thực?

---

## 2. Dữ liệu và cấu hình trong thí nghiệm E3

Giống các thí nghiệm khác trong dự án, dữ liệu **BANKING77** được chia cố định với `seed = 42`:

- **8.502 câu train** (85% tập train gốc): dùng để học từ vựng TF-IDF và xây dựng các cây quyết định.
- **1.501 câu validation** (15% tập train gốc): dùng để so sánh và chọn mô hình cuối cùng.
- **3.080 câu test chính thức:** chỉ dùng để đánh giá khách quan kết quả.

### Đặc trưng đầu vào

E3 lấy khoảng n-gram của SVM tốt nhất ở E2. Với mỗi tổ hợp số cây và số mẫu tối thiểu mỗi lá, Random Forest được huấn luyện hai lần trên cùng dữ liệu, một lần giữ và một lần bỏ từ dừng.

- **Chuẩn hóa văn bản:** Unicode NFKC, chữ thường, mở rộng từ rút gọn (`can't` $\rightarrow$ `can not`), thay số bằng `number` và ký hiệu tiền tệ bằng `currency`.
- **TF-IDF từ đơn** dùng `ngram_range=(1, 1)` và `sublinear_tf=True`. Trên 8.502 câu train, giữ từ dừng tạo 2.143 cột từ vựng, còn bỏ từ dừng tạo 1.937 cột. Chế độ bỏ dùng danh sách từ dừng chung của dự án, vẫn giữ các từ phủ định và từ để hỏi như `not` và `why`.

### Chọn cấu hình Random Forest

Tám cấu hình được chấm trên cùng 1.501 câu validation. Hai chế độ từ dừng dùng cùng seed 42, số cây và kích thước lá để có thể so sánh theo từng cặp.

| Số cây | Mẫu tối thiểu mỗi lá | Accuracy giữ từ dừng | Accuracy bỏ từ dừng | Macro-F1 giữ từ dừng | Macro-F1 bỏ từ dừng |
|---:|---:|---:|---:|---:|---:|
| 100 | 1 | 85,34% | 84,21% | 85,46% | 83,95% |
| 100 | 2 | 82,28% | 78,81% | 82,16% | 78,07% |
| 300 | 1 | 85,88% | 84,14% | 85,88% | 83,97% |
| 300 | 2 | 82,94% | 79,08% | 82,64% | 78,49% |

Giữ từ dừng cho Macro-F1 validation cao hơn ở cả bốn cặp. Với 300 cây và tối thiểu 1 mẫu mỗi lá, giữ từ dừng đạt **85,88%**, bỏ từ dừng đạt **83,97%**, chênh **1,91 điểm phần trăm**. Bộ điều phối cuối dùng cấu hình giữ từ dừng này và ngưỡng 0,28.

Khi mỗi lá cần ít nhất 2 mẫu, bỏ từ dừng làm Macro-F1 giảm 4,09 điểm phần trăm với 100 cây và 4,16 điểm với 300 cây. Khi mỗi lá chỉ cần 1 mẫu, mức giảm tương ứng là 1,51 và 1,91 điểm. Các chênh lệch được tính trước khi làm tròn điểm của từng cấu hình.

Các tham số của cấu hình được chọn như sau.

| Tham số | Giá trị trong dự án | Ý nghĩa |
|---|---|---|
| `n_estimators` | `300` | Xây dựng **300 cây quyết định** độc lập trong rừng |
| `min_samples_leaf` | `1` | Số mẫu huấn luyện tối thiểu trong mỗi lá |
| `criterion` | `"gini"` *(mặc định)* | Dùng độ lẫn Gini để chọn từ và ngưỡng tách tốt nhất ở mỗi nút |
| `bootstrap` | `True` *(mặc định)* | Mỗi cây học trên một mẫu lấy lại có hoàn lại gồm 8.502 câu từ tập train |
| `max_features` | `"sqrt"` *(mặc định)* | Tại mỗi nút chia, chỉ xét ngẫu nhiên $\lfloor\sqrt{2.143}\rfloor = 46$ từ |
| `max_depth` | `None` *(mặc định)* | Cho phép cây mọc sâu đến khi các lá thuần khiết (cùng một ý định) |
| `random_state` | `42` | Cố định ngẫu nhiên để tái lập đúng cùng kết quả |
| `n_jobs` | `-1` khi train, `1` khi đo độ trễ | Train song song trên mọi nhân CPU; đo thời gian dự đoán 1 câu trên 1 luồng để tránh chi phí điều phối luồng |

---

## 3. Random Forest học gì khi huấn luyện?

### Ý tưởng cốt lõi: "300 cây quyết định cùng biểu quyết"

Một **cây quyết định** (*Decision Tree*) phân loại câu hỏi bằng chuỗi câu hỏi Đúng/Sai dạng *"trọng số TF-IDF của từ `refund` có $\le 0{,}45$ hay không?"*. Nhược điểm của một cây đơn lẻ là rất dễ học thuộc lòng tập train (*overfitting*): chỉ cần dữ liệu thay đổi nhẹ, hình dạng cây đã khác hẳn.

**Random Forest** khắc phục điểm yếu này bằng cách huấn luyện **300 cây khác nhau** rồi lấy **trung bình phiếu bầu** của cả rừng. Để 300 cây không giống hệt nhau, thuật toán áp dụng hai cơ chế ngẫu nhiên song song:

1. **Lấy mẫu có hoàn lại (*Bootstrap / Bagging*):** Mỗi cây nhận một bộ 8.502 câu được rút ngẫu nhiên có hoàn lại từ tập train gốc (một số câu xuất hiện lặp lại, khoảng $1/3$ số câu không có mặt ở cây đó).
2. **Chọn ngẫu nhiên tập con đặc trưng (`max_features="sqrt"`):** Tại **mỗi nút chia** của mỗi cây, thuật toán không quét hết cả $2.143$ cột từ vựng mà chỉ rút ngẫu nhiên $\sqrt{2.143} \approx 46$ từ để tìm phép tách tốt nhất. Nhờ vậy, các cây học được những góc nhìn từ vựng đa dạng thay vì chỉ bám vào vài từ phổ biến nhất.

| Thành phần của mô hình | Kích thước trong E3 | Ý nghĩa dễ nhớ |
|---|---:|---|
| $X$ | $8.502 \times 2.143$ | Ma trận TF-IDF đầu vào của tập train |
| $y$ | $8.502$ phần tử | Nhãn thật (1 trong 77 ý định) của từng câu train |
| `estimators_` | $300$ cây | Danh sách 300 cây quyết định đã huấn luyện |
| `feature_importances_` | $2.143$ phần tử | Mức đóng góp trung bình của từng từ vào việc giảm độ lẫn trên cả 300 cây |
| $x$ | $1 \times 2.143$ | Vector TF-IDF của 1 câu cần dự đoán |
| `proba` | $1 \times 77$ | Phân phối xác suất dự đoán cho 77 ý định (trung bình của 300 cây) |

### Cách một cây chọn từ và ngưỡng để chia nhánh (chỉ số Gini)

Tại một nút đang chứa tập câu train có tỷ lệ thuộc các ý định là $p_1, p_2, \dots, p_{77}$, độ lẫn **Gini** được tính bằng:

$$
G = 1 - \sum_{c=1}^{77} p_c^2
$$

- Nếu tất cả câu ở nút đó đều thuộc **cùng 1 ý định** ($p_c = 1$): $G = 1 - 1^2 = 0$ (nút hoàn toàn thuần khiết, không cần chia tiếp).
- Nếu các câu bị **trộn lẫn nhiều ý định**: $G$ tiến gần về $1$. Ví dụ, một nút có 50% *Mất thẻ* và 50% *Hoàn tiền* có $G = 1 - (0{,}5^2 + 0{,}5^2) = 0{,}5$.

Ở mỗi nút, cây thử các cặp `(từ, ngưỡng)` trong số 46 từ được rút ngẫu nhiên và chọn phép tách giúp **giảm tổng độ lẫn Gini của hai nhánh con nhiều nhất**. Quá trình lặp lại cho đến khi các nút lá thuần khiết.

### Ví dụ minh họa với 3 ý định và 5 cây

Giả sử từ vựng TF-IDF chỉ có 3 cột: `refund`, `card`, `transfer`, với 6 câu train thuộc 3 ý định (mỗi ý định 2 câu):

| Câu train | `refund` | `card` | `transfer` | Nhãn |
|---|---:|---:|---:|---|
| 1 | 0,0 | 1,0 | 0,0 | Mất thẻ |
| 2 | 0,1 | 0,9 | 0,0 | Mất thẻ |
| 3 | 0,8 | 0,6 | 0,0 | Yêu cầu hoàn tiền |
| 4 | 0,9 | 0,2 | 0,0 | Yêu cầu hoàn tiền |
| 5 | 0,0 | 0,0 | 1,0 | Chuyển tiền đang chờ |
| 6 | 0,0 | 0,2 | 0,9 | Chuyển tiền đang chờ |

Huấn luyện `RandomForestClassifier(n_estimators=5, random_state=42)` trên 6 hàng này tạo ra 5 cây khác nhau. Hai trong số 5 cây đó có luật quyết định như sau:

- **Cây 1 (`estimators_[0]`):**
  - Nếu `refund > 0,45` $\rightarrow$ **Yêu cầu hoàn tiền**.
  - Ngược lại (`refund <= 0,45`): nếu `card > 0,45` $\rightarrow$ **Mất thẻ**, còn nếu `card <= 0,45` $\rightarrow$ **Chuyển tiền đang chờ**.
- **Cây 5 (`estimators_[4]`):** *(do rút mẫu bootstrap và tập con từ khác nên không tách theo `refund`)*
  - Nếu `transfer > 0,45` $\rightarrow$ **Chuyển tiền đang chờ**.
  - Ngược lại (`transfer <= 0,45`): nếu `card > 0,55` $\rightarrow$ **Mất thẻ**, còn nếu `card <= 0,55` $\rightarrow$ **Yêu cầu hoàn tiền**.

---

## 4. Quá trình suy luận (dự đoán một câu mới)

Xét câu `I want a refund for a card payment.` với vector TF-IDF $x = (\text{refund}=0{,}8,\ \text{card}=0{,}6,\ \text{transfer}=0{,}0)$. Câu này đi đồng thời qua cả 5 cây:

- **Ở Cây 1:** kiểm tra `refund = 0,8 > 0,45` $\rightarrow$ dự đoán **Yêu cầu hoàn tiền** `(0, 1, 0)`.
- **Ở Cây 2, 3, 4:** tương tự đều dự đoán **Yêu cầu hoàn tiền** `(0, 1, 0)`.
- **Ở Cây 5:** kiểm tra `transfer = 0,0 <= 0,45`, sau đó `card = 0,6 > 0,55` $\rightarrow$ đoán nhầm sang **Mất thẻ** `(1, 0, 0)`.

Sau khi mọi cây đi tới nút lá, `RandomForestClassifier` lấy **trung bình phân phối xác suất** của toàn bộ các cây:

| Cây | Xác suất *Mất thẻ* | Xác suất *Yêu cầu hoàn tiền* | Xác suất *Chuyển tiền đang chờ* |
|---|---:|---:|---:|
| Cây 1 | 0,00 | 1,00 | 0,00 |
| Cây 2 | 0,00 | 1,00 | 0,00 |
| Cây 3 | 0,00 | 1,00 | 0,00 |
| Cây 4 | 0,00 | 1,00 | 0,00 |
| Cây 5 | 1,00 | 0,00 | 0,00 |
| **Trung bình 5 cây (`predict_proba`)** | **0,20** | **0,80** | **0,00** |

Dù Cây 5 bị nhầm vì câu có nhắc đến `card`, **4/5 cây còn lại** đồng thuận chọn **Yêu cầu hoàn tiền** (xác suất **0,80**), nên cả rừng vẫn đưa ra dự đoán đúng. Đây chính là sức mạnh của cơ chế biểu quyết tập thể trong Random Forest.

Trên bài toán thật có 77 ý định và 300 cây, mỗi câu mới sẽ chạy qua toàn bộ **300 cây**, thu được 300 vector xác suất dài 77 phần tử rồi lấy trung bình cộng để chọn ý định có xác suất cao nhất.

---

## 5. Kết quả thí nghiệm E3 và so sánh mô hình

Bảng dưới đối chiếu bốn phép thử E1–E3 sau khi học trên cùng **8.502 câu train**. Hai dòng SVM ứng với hai cách tạo đặc trưng. Dòng Random Forest dùng cấu hình đứng đầu trong tám cấu hình kết hợp số cây, số mẫu tối thiểu mỗi lá và cách xử lý từ dừng. Độ trễ là trung vị khi dự đoán lần lượt 200 câu test trên một luồng CPU.

| Thí nghiệm & mô hình | Đặc trưng | Val Accuracy | Val Macro-F1 | Test Accuracy | Test Macro-F1 | Độ trễ (ms/câu) |
|---|---|---:|---:|---:|---:|---:|
| E1 Naive Bayes (`alpha=0,03`) | Từ đơn + cụm 2 từ, bỏ từ dừng | 82,94% | 82,20% | 81,95% | 81,84% | 7,6299 |
| **E2 SVM tuyến tính (`C=1,0`)** | **Từ đơn, giữ từ dừng** | **89,67%** | **89,44%** | **89,16%** | **89,16%** | **1,1369** |
| E2 SVM từ đơn + cụm hai từ (`C=1`) | Từ đơn + cụm hai từ, giữ từ dừng | 89,14% | 89,28% | 88,99% | 89,01% | 1,2080 |
| **E3 Random Forest (300 cây, tối thiểu 1 mẫu/lá)** | **Từ đơn, giữ từ dừng** | **85,88%** | **85,88%** | **86,88%** | **86,82%** | **51,7146** |

### Ba nhận xét rút ra từ kết quả

1. **Random Forest xếp giữa Naive Bayes và SVM theo Macro-F1.** Random Forest đạt **85,88% Macro-F1 validation** và **86,82% Macro-F1 test** — cao hơn Naive Bayes lần lượt **+3,68** và **+4,98 điểm phần trăm**. Mô hình thấp hơn SVM tuyến tính **3,56 điểm phần trăm** trên validation (`85,88%` so với `89,44%`).
2. **Vì sao Random Forest kém SVM trên văn bản TF-IDF?** Ma trận TF-IDF rất thưa (2.143 cột nhưng mỗi câu chỉ có vài từ khác 0). Tại mỗi nút chia, cây chỉ được xét **1 từ tại một thời điểm** trong 46 cột ngẫu nhiên nên khó kết hợp đồng thời nhiều từ khóa yếu như phép cộng trọng số tuyến tính của SVM.
3. **Random Forest có độ trễ dự đoán cao nhất.** Trung vị thời gian dự đoán là **51,71 ms/câu**, chậm hơn SVM từ đơn khoảng **45 lần** (`1,14 ms/câu`). Mỗi lần dự đoán, Random Forest phải duyệt cả **300 cây** rồi cộng gộp xác suất cho 77 lớp.

---

## 6. Vai trò trong hệ thống điều phối (E4)

Random Forest lấy xác suất trung bình từ các cây. Cấu hình được chọn (300 cây, tối thiểu 1 mẫu mỗi lá) có ngưỡng điều phối 0,28 trên validation. Demo lưu cấu hình này cùng MNB và SVM để người dùng chọn khi dự đoán. Sau khi học trên 10.003 câu, Random Forest đạt **87,31% accuracy** và **87,28% Macro-F1** trên 3.080 câu test. Với ngưỡng 0,28, hệ thống tự chuyển 2.630 câu, chuyển sai 33 câu (**1,25%** trong số tự chuyển) và hỏi lại 450 câu (**14,61%** tổng số câu).

---

## 7. Ưu và nhược điểm của Random Forest

| Ưu điểm | Nhược điểm |
|---|---|
| **Hạn chế quá khớp tốt hơn cây đơn lẻ.** Cơ chế lấy mẫu bootstrap kết hợp chọn ngẫu nhiên $\sqrt{N}$ đặc trưng giúp 300 cây bù trừ sai sót cho nhau. | **Không tối ưu cho văn bản TF-IDF thưa nhiều chiều.** Chia nhánh theo từng cột đơn lẻ kém hiệu quả hơn tổ hợp tuyến tính khi số từ vựng lên tới hàng nghìn cột. |
| **Tự nắm được quan hệ phi tuyến và tổ hợp từ.** Một nhánh cây đi qua `card > 0` rồi `not > 0` có thể tự học tương tác giữa các từ mà không cần tạo sẵn cụm 2 từ. | **Tốc độ dự đoán chậm và tốn bộ nhớ.** Phải lưu và duyệt qua 300 cây rất sâu cho 77 lớp, khiến độ trễ đạt ~52 ms/câu (chậm hơn SVM ~45 lần). |
| **Ít nhạy với thang đo và cung cấp độ quan trọng đặc trưng.** Có thể xem `feature_importances_` để biết những từ nào đóng góp nhiều nhất vào việc phân loại tổng thể. | **Khó giải thích cụ thể từng câu dự đoán.** Không dễ nhìn rõ vì sao một câu cụ thể được cộng/trừ điểm như bảng trọng số `coef_` của SVM hay `feature_log_prob_` của MNB. |

# Báo cáo thực nghiệm SVM tuyến tính trên BANKING77

## 1. Mục tiêu và lý do dùng SVM tuyến tính

Dự án giải bài toán **nhận diện 77 ý định ngân hàng** từ câu hỏi tiếng Anh của khách hàng, sau đó điều phối yêu cầu đến 1 trong 8 trợ lý phù hợp. Trong thí nghiệm **E2**, dự án sử dụng **SVM tuyến tính** (*Linear Support Vector Machine*) thông qua lớp `LinearSVC` của thư viện `scikit-learn`.

Kết quả thực nghiệm cho thấy cấu hình tốt nhất của dự án là **TF-IDF từ đơn, giữ từ dừng, $C = 1$**. SVM từ đơn đạt **89,44% Macro-F1 validation**, đứng đầu trong 28 cấu hình của ba họ mô hình. Demo dùng SVM làm mặc định và cũng cho phép chọn MNB hoặc Random Forest.

### Vì sao SVM tuyến tính hợp với dữ liệu văn bản TF-IDF?

- **Xử lý tốt dữ liệu nhiều chiều và thưa:** Ma trận TF-IDF có từ hàng nghìn đến hàng chục nghìn cột (mỗi cột là một từ hoặc cụm từ), nhưng mỗi câu hỏi ngắn chỉ chứa vài từ nên phần lớn các ô đều bằng $0$. SVM tuyến tính hoạt động rất nhanh và ổn định trên dạng dữ liệu này.
- **Học trọng số trực tiếp cho từng từ (cả chiều dương lẫn chiều âm):** Với mỗi ý định, SVM gán một trọng số cho từng từ. Từ nào đặc trưng cho ý định đó sẽ có trọng số **dương** (kéo điểm lên), còn từ thuộc ý định khác sẽ có trọng số **âm** (kéo điểm xuống). Ví dụ, từ `refund` kéo mạnh điểm của nhãn **Yêu cầu hoàn tiền**, trong khi `transfer` lại kéo điểm của nhãn đó xuống.

---

## 2. Dữ liệu và cách tạo đặc trưng

Bộ dữ liệu **BANKING77** (PolyAI) gồm **10.003 câu train gốc** và **3.080 câu test chính thức** (40 câu cho mỗi ý định). Để chọn mô hình và siêu tham số khách quan mà không "nhìn trộm" tập test, dự án tách **15%** tập train gốc làm tập validation (phân tầng theo nhãn, `seed = 42`):

- **8.502 câu train:** dùng để học từ vựng TF-IDF và huấn luyện tham số SVM.
- **1.501 câu validation:** dùng để so sánh cấu hình và chọn mô hình, ngưỡng tin cậy.
- **3.080 câu test chính thức:** chỉ dùng để đánh giá khách quan kết quả cuối cùng.

Trước khi đưa vào `LinearSVC`, mỗi câu hỏi đi qua 3 bước xử lý:

1. **Chuẩn hóa văn bản:** Chuẩn hóa Unicode (NFKC), chuyển chữ thường, thống nhất dấu nháy, tách dạng rút gọn (ví dụ `can't` $\rightarrow$ `can not`), và thay ký hiệu tiền tệ thành `currency`, chữ số thành `number`.
2. **Tách đặc trưng và lọc từ dừng:** Thí nghiệm E2 thử kết hợp 2 cách tách từ và 2 chế độ từ dừng:
   - **Từ đơn** (`ngram_range=(1, 1)`): chỉ lấy từng từ riêng lẻ. Ví dụ `card not working` $\rightarrow$ `card`, `not`, `working`.
   - **Từ đơn + cụm hai từ** (`ngram_range=(1, 2)`): lấy thêm các cặp 2 từ đứng cạnh nhau. Ví dụ `card not working` $\rightarrow$ `card`, `not`, `working`, `card not`, `not working`.
   - **Bỏ / giữ từ dừng:** Khi bật chế độ bỏ từ dừng, danh sách lọc của dự án vẫn **giữ lại từ phủ định** (`not`, `no`, `never`...) và **từ để hỏi** (`why`, `how`, `where`...) để không làm đổi nghĩa câu.
3. **Biểu diễn TF-IDF:** Học từ vựng và trọng số IDF **chỉ trên phần dữ liệu train** (bật `sublinear_tf=True` để giảm ảnh hưởng của từ lặp lại nhiều lần), sau đó biến đổi validation, test và câu mới theo đúng bảng từ vựng này.

Số cột đặc trưng ($N$) sinh ra trên 8.502 câu train thay đổi rất rõ giữa các cấu hình:

| Cấu hình đặc trưng | Số cột TF-IDF ($N$) |
|---|---:|
| Từ đơn, bỏ từ dừng | 1.937 |
| Từ đơn, giữ từ dừng | 2.143 |
| Từ đơn + cụm hai từ, bỏ từ dừng | 16.124 |
| Từ đơn + cụm hai từ, giữ từ dừng | 21.047 |

Mỗi trong 4 cách tạo đặc trưng trên được thử với 3 giá trị tham số $C \in \{0{,}3;\ 1{,}0;\ 3{,}0\}$, tạo thành tổng cộng **$4 \times 3 = 12$ cấu hình** trong thí nghiệm E2.

---

## 3. SVM tuyến tính học gì khi huấn luyện?

### Ý tưởng cốt lõi: Chia 77 ý định thành 77 bài toán "Có / Không"

Bản chất của SVM là bộ phân loại nhị phân (chỉ phân biệt 2 nhóm: $+1$ và $-1$). Để phân loại **77 ý định**, `LinearSVC` dùng chiến lược **một nhãn so với tất cả nhãn còn lại** (*one-vs-rest*):

- Hệ thống huấn luyện **77 bộ phân loại độc lập**, dùng chung ma trận đầu vào $X$.
- Với bộ phân loại phụ trách ý định $c$: mọi câu thuộc ý định $c$ được gán mã **$+1$**, còn tất cả câu thuộc 76 ý định khác được gán mã **$-1$**.
- Mỗi bộ phân loại học một vector trọng số $w_c$ (ứng với $N$ từ/cụm từ) và một hệ số chặn $b_c$.

Khi có một câu biểu diễn bằng vector TF-IDF $x$, điểm của câu đó trên bộ phân loại $c$ là:

$$
s_c(x) = x \cdot w_c + b_c
$$

Ranh giới phân loại nằm tại $s_c(x) = 0$: điểm càng dương thì câu càng giống ý định $c$, điểm càng âm thì càng không giống.

| Ma trận / vector | Kích thước trong E2 | Ý nghĩa dễ nhớ |
|---|---:|---|
| $X$ | $8.502 \times N$ | Bảng đầu vào: mỗi hàng là vector TF-IDF của 1 câu train |
| $y_c$ | $8.502$ phần tử | Nhãn $+1$ / $-1$ cho bộ phân loại của ý định $c$ |
| `coef_` | $77 \times N$ | Bảng trọng số đã học: mỗi hàng $w_c$ là trọng số của 1 ý định |
| `intercept_` | $77$ phần tử | Hệ số chặn $b_c$ của từng ý định |
| $x$ | $1 \times N$ | Vector TF-IDF của 1 câu cần dự đoán |
| `scores` | $1 \times 77$ | Điểm quyết định SVM của câu đó trên cả 77 ý định |

### Cách bộ tối ưu điều chỉnh trọng số: Biên an toàn và tham số $C$

SVM không chỉ cần phân loại đúng phía (dương cho $+1$, âm cho $-1$) mà còn muốn tạo ra một **biên an toàn (*margin*)** càng rộng càng tốt:

- Câu mang nhãn $+1$ cần đạt điểm **$s_c(x) \ge +1$**.
- Câu mang nhãn $-1$ cần đạt điểm **$s_c(x) \le -1$**.
- Vùng nằm giữa $(-1,\ +1)$ là vùng chưa đủ chắc chắn — câu rơi vào vùng này (hoặc bị đoán sai phía) sẽ bị tính phạt.

Cụ thể, `LinearSVC` dùng hàm mất mát mặc định **`squared_hinge`**. Mức phạt của mỗi câu được tính bằng:

$$
\mathrm{loss} = \max\bigl(0,\ 1 - y_c\,s_c(x)\bigr)^2
$$

Ví dụ với một câu mang nhãn thật $y_c = +1$:

- Nếu mô hình chấm $s_c(x) = +1{,}2$ (vượt biên $+1$): mức phạt $= 0$.
- Nếu mô hình chấm $s_c(x) = +0{,}4$ (đúng phía nhưng chưa đạt biên): mức phạt $= (1 - 0{,}4)^2 = 0{,}36$.
- Nếu mô hình chấm $s_c(x) = -0{,}5$ (sai phía hoàn toàn): mức phạt $= (1 - (-0{,}5))^2 = 2{,}25$ (phạt rất nặng).

Trong quá trình huấn luyện, bộ tối ưu vừa muốn **giảm tổng mức phạt** trên tập train, vừa muốn **giữ độ lớn trọng số nhỏ** (điều chuẩn L2 để biên rộng và tránh học thuộc lòng). Tham số **$C$** kiểm soát sự đánh đổi này:

- **$C$ nhỏ** (ví dụ $0{,}3$): ưu tiên trọng số đơn giản và biên rộng, chấp nhận bỏ qua một số câu khó $\rightarrow$ dễ thiếu khớp (*underfitting*) nếu quá nhỏ.
- **$C$ lớn** (ví dụ $3{,}0$): phạt rất nặng mọi câu vi phạm biên trên tập train $\rightarrow$ mô hình cố khớp sát tập train nên dễ quá khớp (*overfitting*).

### Ví dụ minh họa với 3 ý định

Giả sử từ vựng TF-IDF chỉ có 3 cột theo thứ tự: `refund`, `card`, `transfer`. Xét 3 câu train minh họa và bảng mã hóa nhãn *one-vs-rest* tương ứng:

| Câu train | Vector TF-IDF (`refund`, `card`, `transfer`) | Nhãn *Mất thẻ* | Nhãn *Yêu cầu hoàn tiền* | Nhãn *Chuyển tiền đang chờ* |
|---|---|---:|---:|---:|
| `I lost my card.` | $(0,\ 1,\ 0)$ | $+1$ | $-1$ | $-1$ |
| `I want a refund for a card payment.` | $(0{,}8,\ 0{,}6,\ 0)$ | $-1$ | $+1$ | $-1$ |
| `My transfer is still pending.` | $(0,\ 0,\ 1)$ | $-1$ | $-1$ | $+1$ |

Khi chạy `LinearSVC(C=1.0, random_state=42)` trên 3 câu này, ta thu được bảng trọng số `coef_` và hệ số chặn `intercept_`:

| Bộ phân loại | Trọng số `refund` | Trọng số `card` | Trọng số `transfer` | Hệ số chặn (`intercept_`) |
|---|---:|---:|---:|---:|
| Mất thẻ | −0,7919 | **+0,6384** | −0,4970 | −0,2545 |
| Yêu cầu hoàn tiền | **+0,9859** | −0,2505 | −0,4970 | −0,2545 |
| Chuyển tiền đang chờ | −0,3394 | −0,6788 | **+0,7394** | −0,1091 |

**Cách đọc bảng trọng số:** Nhìn vào hàng **Yêu cầu hoàn tiền**, từ `refund` mang trọng số dương rất mạnh (`+0,9859`), còn `card` (`−0,2505`) và `transfer` (`−0,4970`) mang trọng số âm. Nhờ đó, câu có từ `refund` sẽ được đẩy điểm lên cao, trong khi câu chỉ nói về `card` hay `transfer` sẽ bị kéo điểm xuống.

---

## 4. Quá trình suy luận (dự đoán một câu mới)

Lấy lại câu `I want a refund for a card payment.` với vector $x = (0{,}8,\ 0{,}6,\ 0)$ để kiểm tra cách SVM tính điểm.

Với bộ phân loại **Yêu cầu hoàn tiền**, ta nhân từng cột của $x$ với trọng số tương ứng trong hàng đó rồi cộng hệ số chặn:

$$
s_{\text{hoàn tiền}}(x)
= 0{,}8 \times 0{,}9859 + 0{,}6 \times (-0{,}2505) + 0 \times (-0{,}4970) + (-0{,}2545)
\approx 0{,}3838
$$

Làm tương tự cho 2 bộ phân loại còn lại, ta có bảng điểm của cả 3 ý định:

| Bộ phân loại | Điểm quyết định từ mô hình |
|---|---:|
| Mất thẻ | −0,5051 |
| Yêu cầu hoàn tiền | **+0,3838** |
| Chuyển tiền đang chờ | −0,7879 |

- Bộ phân loại **Yêu cầu hoàn tiền** đạt điểm cao nhất (`+0,3838`) nên mô hình dự đoán đúng nhãn này.
- Lưu ý rằng dù đoán đúng phía ($> 0$), điểm `+0,3838` vẫn chưa vượt biên `+1`, nên trong lúc train câu này vẫn chịu mức phạt $(1 - 0{,}3838)^2 \approx 0{,}38$.

Trên bài toán thật có 77 ý định, `LinearSVC` tính toàn bộ 77 điểm trong một phép nhân ma trận duy nhất:

```python
scores = x @ svm.coef_.T + svm.intercept_   # (1 × N) @ (N × 77) -> (1 × 77)
```

> **Lưu ý quan trọng:** Các con số trong `scores` (như `+0,3838` hay `−0,5051`) chỉ là **điểm quyết định** (có thể âm hoặc lớn hơn 1, tổng không bằng 1), **chưa phải xác suất**. Vì vậy, để đặt ngưỡng tin cậy cho bài toán điều phối, dự án cần thêm bước hiệu chỉnh xác suất ở Mục 6.

---

## 5. Kết quả thí nghiệm E2

Dự án dùng hai chỉ số đánh giá chính:

- **Accuracy:** tỷ lệ câu dự đoán đúng trên tổng số câu.
- **Macro-F1:** tính điểm F1 riêng cho từng ý định rồi lấy trung bình cộng trên cả 77 ý định (giúp các ý định ít mẫu và nhiều mẫu có vai trò ngang nhau).

Mọi quyết định chọn cấu hình đều dựa trên **Macro-F1 trên tập validation** để tránh rò rỉ dữ liệu từ tập test.

### Bảng kết quả toàn bộ 12 cấu hình trên tập validation (1.501 câu)

| Đặc trưng | Từ dừng | $C$ | Accuracy validation | Macro-F1 validation |
|---|---|---:|---:|---:|
| Từ đơn | Bỏ | 0,3 | 84,61% | 84,10% |
| Từ đơn | Bỏ | 1,0 | 86,48% | 86,23% |
| Từ đơn | Bỏ | 3,0 | 85,68% | 85,29% |
| Từ đơn | Giữ | 0,3 | 88,81% | 88,63% |
| **Từ đơn** | **Giữ** | **1,0** | **89,67%** | **89,44%** |
| Từ đơn | Giữ | 3,0 | 88,74% | 88,66% |
| Từ đơn + cụm hai từ | Bỏ | 0,3 | 84,81% | 83,93% |
| Từ đơn + cụm hai từ | Bỏ | 1,0 | 85,74% | 85,40% |
| Từ đơn + cụm hai từ | Bỏ | 3,0 | 85,41% | 84,97% |
| Từ đơn + cụm hai từ | Giữ | 0,3 | 88,34% | 88,30% |
| Từ đơn + cụm hai từ | Giữ | 1,0 | 89,14% | 89,28% |
| Từ đơn + cụm hai từ | Giữ | 3,0 | 88,61% | 88,63% |

### Ba nhận xét rút ra từ bảng validation

1. **Giữ từ dừng vượt trội rõ rệt so với bỏ từ dừng:** Ở cấu hình từ đơn tại $C = 1$, giữ từ dừng đạt **89,44%**, cao hơn tới **3,21 điểm phần trăm** so với bỏ từ dừng (**86,23%**). Lý do là trong các câu hỏi ngân hàng ngắn, nhiều từ chức năng và giới từ (như `to`, `from`, `into`, `for`) mang thông tin phân biệt ý định quan trọng.
2. **Thêm cụm hai từ không giúp cải thiện:** Cấu hình từ đơn + cụm hai từ tốt nhất đạt **89,28%**, thấp hơn **0,16 điểm phần trăm** so với chỉ dùng từ đơn (**89,44%**), dù số cột TF-IDF tăng gần 10 lần (từ 2.143 lên 21.047 cột).
3. **$C = 1{,}0$ là điểm cân bằng tốt nhất:** Mọi nhóm cấu hình đều đạt đỉnh tại $C = 1{,}0$; giảm xuống $0{,}3$ hay tăng lên $3{,}0$ đều làm giảm nhẹ Macro-F1.

Với cùng TF-IDF từ đơn, SVM ở `C=1` đạt Macro-F1 validation **89,44%** khi giữ từ dừng và **86,23%** khi bỏ. Random Forest ở 300 cây và tối thiểu 1 mẫu mỗi lá đạt lần lượt **85,88%** và **83,97%** trên cùng 1.501 câu.

### Đối chiếu hai cấu hình SVM tốt nhất trên tập test (3.080 câu)

| Hai cấu hình SVM tốt nhất theo loại đặc trưng (train trên 8.502 câu) | Accuracy test | Macro-F1 test | Trung vị thời gian dự đoán |
|---|---:|---:|---:|
| **Từ đơn, giữ từ dừng, $C=1$** | **89,16%** | **89,16%** | 1,1369 ms/câu |
| Từ đơn + cụm hai từ, giữ từ dừng, $C=1$ | 88,99% | 89,01% | 1,2080 ms/câu |

*(Thời gian dự đoán được đo trung vị trên 200 câu test chạy từng câu một trên 1 luồng CPU, đã bao gồm bước biến đổi TF-IDF.)*

---

## 6. Hiệu chỉnh xác suất và điều phối yêu cầu (Thí nghiệm E4)

Vì `LinearSVC` chỉ trả về điểm quyết định thô, thí nghiệm E4 thực hiện 3 bước để biến mô hình thành bộ điều phối hoàn chỉnh:

1. **Hiệu chỉnh xác suất (Platt scaling):** Dùng `CalibratedClassifierCV(method="sigmoid", cv=5)` để ánh xạ điểm quyết định SVM sang xác suất thuộc $[0, 1]$ cho cả 77 ý định. Bộ hiệu chỉnh **bọc trọn cả pipeline TF-IDF + SVM**, nên ở mỗi lượt kiểm định chéo, từ vựng TF-IDF chỉ được học từ phần train của lượt đó — hoàn toàn không bị rò rỉ dữ liệu.
2. **Chọn ngưỡng tin cậy trên validation (1.501 câu):** Hệ thống quét các ngưỡng từ `0,00` đến `0,99` với mục tiêu tìm **ngưỡng nhỏ nhất** (để ít phải hỏi lại khách hàng nhất) mà vẫn giữ **tỷ lệ chuyển sai trợ lý $\le 2\%$**.
   - Sau hiệu chỉnh, ý định có xác suất cao nhất đạt **89,57% Macro-F1** trên 1.501 câu validation. Macro-F1 **89,44%** ở E2 dùng nhãn do SVM dự đoán trực tiếp. Ngưỡng **0,48** quyết định chuyển tiếp hay hỏi lại sau khi đã xếp hạng ý định.
   - Tại ngưỡng `0,48` trên validation: hệ thống tự động chuyển **1.331/1.501** yêu cầu, chỉ chuyển sai **26 câu** (**1,95%**, giảm mạnh so với mức **4,60%** khi luôn chuyển) và hỏi lại **170 câu** (**11,33%**).
3. **Huấn luyện mô hình cuối và đánh giá trên tập test (3.080 câu):**
   - Sau khi chốt cấu hình (**Linear SVM, $C=1$, từ đơn, giữ từ dừng**) và ngưỡng (**`0,48`**), hệ thống huấn luyện lại pipeline hiệu chỉnh trên **toàn bộ 10.003 câu train gốc** để tận dụng tối đa dữ liệu.
   - Quy tắc điều phối khi vận hành:
     - Nếu xác suất cao nhất **$\ge 0{,}48$**: chuyển thẳng đến trợ lý tương ứng trong bảng ánh xạ 77 ý định $\rightarrow$ 8 trợ lý.
     - Nếu xác suất cao nhất **$< 0{,}48$**: hỏi lại khách hàng kèm **3 ý định có điểm cao nhất** để làm rõ.

Trên tập test chính thức (3.080 câu), mô hình cuối đạt **90,13% accuracy** và **90,14% Macro-F1** về nhận diện ý định. Hiệu quả điều phối so với phương án luôn chuyển tiếp như sau:

| Chính sách trên 3.080 câu test | Số câu tự động chuyển | Chuyển sai trong số đã chuyển | Hỏi lại trên toàn bộ test |
|---|---:|---:|---:|
| Luôn chuyển (không hỏi lại) | 3.080 | 114 / 3.080 (**3,70%**) | 0% |
| **Dùng ngưỡng 0,48** | **2.760** | **37 / 2.760 (1,34%)** | **320 / 3.080 (10,39%)** |

Như vậy, chỉ cần hỏi lại khoảng **1/10 khách hàng** (10,39%), hệ thống đã giảm số yêu cầu chuyển sai trợ lý từ **114 xuống còn 37** (giảm khoảng **2/3 số lỗi điều phối**).

---

## 7. Ưu và nhược điểm của SVM tuyến tính

| Ưu điểm | Nhược điểm |
|---|---|
| **Rất hợp với TF-IDF nhiều chiều và thưa.** Huấn luyện ổn định, suy luận chỉ cần một phép nhân ma trận nên rất nhanh (khoảng 1,14 ms/câu ở bước E2). | **Bỏ qua trật tự câu ở mức ngữ nghĩa sâu.** Cấu hình từ đơn không xét thứ tự từ; cụm hai từ chỉ nắm được cụm 2 từ liền kề. |
| **Học ranh giới phân biệt rõ ràng giữa các lớp.** Mỗi bộ phân loại học cả từ ủng hộ (trọng số dương) lẫn từ loại trừ (trọng số âm) nhờ cơ chế *one-vs-rest*. | **Không tự học được tổ hợp từ phức tạp.** Điểm số là tổng tuyến tính các đóng góp riêng lẻ; muốn mô hình hiểu một cụm như `not working` phải chủ động tạo đặc trưng cụm từ đó. |
| **Dễ kiểm tra và giải thích.** Có thể nhìn trực tiếp vào bảng trọng số `coef_` để biết từ nào đang kéo điểm của một ý định lên hay xuống. | **Không có sẵn xác suất tin cậy.** Điểm quyết định thô của `LinearSVC` cần thêm bước hiệu chỉnh (`CalibratedClassifierCV`) mới dùng được cho ngưỡng hỏi lại. |

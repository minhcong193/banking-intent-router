NHẬN DIỆN Ý ĐỊNH VÀ ĐIỀU PHỐI YÊU CẦU KHÁCH HÀNG ĐẾN CÁC AI AGENT NGÂN HÀNG
Bài tập lớn IT3190 - Nhập môn Học máy và Khai phá dữ liệu
Sinh viên: Cao Thu Hằng - MSSV 20260263E

======================================================================
1. GIỚI THIỆU
======================================================================

Hệ thống đọc câu hỏi tiếng Anh của khách hàng, dự đoán 1 trong 77 ý định
của bộ dữ liệu BANKING77 kèm độ tin cậy, rồi quyết định:
  - độ tin cậy >= ngưỡng  -> tra bảng ánh xạ, chuyển đến 1 trong 8 trợ lý (agent);
  - độ tin cậy <  ngưỡng  -> hỏi lại khách hàng, gợi ý 3 ý định có điểm cao nhất.

Câu hỏi nghiên cứu: nếu hệ thống hỏi lại khi không chắc chắn thì tỷ lệ
chuyển sai giảm bao nhiêu, và bao nhiêu khách hàng phải trả lời thêm?

Trả lời ngắn (tập test chính thức, 3.080 câu):
  - luôn chuyển tiếp (không hỏi lại): chuyển sai 3,70% (114 yêu cầu);
  - ngưỡng 0,48 (chọn trên validation): chuyển sai 1,34% (37/2.760 yêu cầu
    được chuyển), đổi lại 10,4% khách hàng (320 người) phải làm rõ.

Phạm vi: phần trợ lý chỉ là mô phỏng tiếp nhận, không thực hiện giao dịch.

======================================================================
2. CẤU TRÚC THƯ MỤC
======================================================================

banking-intent-router/
  README.txt              tài liệu này
  requirements.txt        thư viện và phiên bản cố định
  pyproject.toml          cấu hình ruff (kiểm tra code) và pytest
  data/
    raw/train.csv         10.003 câu huấn luyện (BANKING77)
    raw/test.csv          3.080 câu kiểm tra (40 câu mỗi ý định)
    routing_map.csv       BẢNG ÁNH XẠ 77 ý định -> 8 trợ lý (mục 6)
  banking_router/         mã nguồn chính
    config.py             đường dẫn và hằng số (seed, tỷ lệ val, mục tiêu chuyển sai...)
    text.py               chuẩn hoá văn bản, danh sách từ dừng giữ lại từ phủ định
    data.py               đọc dữ liệu, chia train/val phân tầng, đọc bảng ánh xạ
    models.py             dựng pipeline TF-IDF + bộ phân loại, hiệu chỉnh xác suất
    metrics.py            accuracy, macro-F1, tỷ lệ chuyển sai, tỷ lệ hỏi lại, chọn ngưỡng
    routing.py            IntentRouter: dự đoán, quyết định chuyển/hỏi lại, lưu/nạp mô hình
    experiments.py        chạy toàn bộ thí nghiệm E1-E4, lưu mô hình và báo cáo
    plots.py              vẽ các hình trong reports/figures
    predict.py            dự đoán từ dòng lệnh
    download.py           tải lại dữ liệu gốc nếu cần
  api/                    BACKEND FastAPI
    main.py               các endpoint /api/* và phục vụ frontend ở /
    service.py            nghiệp vụ demo (gọi IntentRouter, đường đánh đổi, danh sách trợ lý)
    schemas.py            kiểu dữ liệu vào/ra của API (Pydantic)
    __main__.py           chạy demo bằng một lệnh: python -m api
  frontend/               FRONTEND web (HTML/CSS/JS thuần, không cần build)
    index.html, styles.css, app.js, assets/hust-logo.png
  run_demo.bat            chạy demo trên Windows (nháy đúp)
  run_demo.sh             chạy demo trên macOS/Linux
  app/streamlit_app.py    giao diện demo dự phòng bằng Streamlit
  tests/                  kiểm thử tự động cho dữ liệu, điều phối, API và demo
  models/demo.joblib      gói ba bộ điều phối và bảng kết quả cho cả hai giao diện
  models/router.joblib    mô hình cuối cùng (sinh ra khi chạy experiments)
  reports/                bảng kết quả .csv, results.json và hình .png (sinh ra khi chạy)

======================================================================
3. CÀI ĐẶT VÀ CHẠY
======================================================================

Yêu cầu: Python >= 3.11, chạy trên CPU, không cần GPU. Đã kiểm tra với
Python 3.13.

  pip install -r requirements.txt

Các lệnh (chạy tại thư mục gốc banking-intent-router/):

  a) Huấn luyện và chạy toàn bộ thí nghiệm:
       python -m banking_router.experiments
     Kết quả ghi vào models/demo.joblib, models/router.joblib và reports/.

  b) Dự đoán từ dòng lệnh:
       python -m banking_router.predict "I lost my card" "It was declined"
       python -m banking_router.predict "It's missing" --threshold 0.7

  c) Mở demo (backend + frontend):
       python -m api
     Trình duyệt tự mở http://localhost:8000. Tài liệu API tự sinh ở
     http://localhost:8000/docs. Demo kiểm tra gói ba mô hình và tự huấn luyện
     khi thiếu. Xem hướng dẫn triển khai trong reports/trien-khai-mo-hinh.md.
     Trên Windows có thể nháy đúp run_demo.bat (cài thư viện rồi chạy demo).
     Đổi cổng: python -m api --port 9000. Dừng: Ctrl+C.
     Giao diện dự phòng: streamlit run app/streamlit_app.py (cổng 8501).

  d) Kiểm thử và kiểm tra code sạch:
       pytest
       ruff check .
       ruff format --check .

  e) Tải lại dữ liệu gốc (chỉ cần khi thư mục data/raw bị xoá):
       python -m banking_router.download

Lưu ý: file models/router.joblib được lưu bằng scikit-learn 1.9.1. Nếu máy
dùng phiên bản khác, hãy chạy lại lệnh (a) để huấn luyện lại.

API của backend:
  GET  /api/training    trạng thái nạp hoặc huấn luyện; POST để thử lại sau lỗi
  GET  /api/experiments danh sách mô hình, ngưỡng và kết quả các phép thử
  GET  /api/health    trạng thái, cấu hình mô hình, ngưỡng mặc định
  POST /api/route     {"text": "...", "model": "linear_svm"} -> ý định, top-3, quyết định
                      chuyển/hỏi lại và lời tiếp nhận của trợ lý (mô phỏng)
  GET  /api/curve     tỷ lệ chuyển sai và hỏi lại trên tập test theo từng ngưỡng
  GET  /api/agents    8 trợ lý và các ý định thuộc từng trợ lý
  GET  /api/examples  4 câu mẫu cho demo
  Ví dụ: curl -X POST localhost:8000/api/route -H "Content-Type: application/json"
              -d "{\"text\": \"I lost my card\"}"

Kịch bản demo gợi ý (các con số minh họa dùng SVM tuyến tính):
  1. "I lost my card"            câu rõ nghĩa -> chuyển đến trợ lý Thẻ (80,0%)
  2. "i lost my crad yesturday"  câu có lỗi chính tả -> vẫn chuyển đến Thẻ (86,4%)
  3. "It was declined"           câu mơ hồ -> hỏi lại; 3 gợi ý thuộc 3 trợ lý khác
                                 nhau (Chuyển tiền 38,3%, Thanh toán 35,3%,
                                 Rút tiền mặt 19,3%)
  4. "It's missing"              câu mơ hồ nhưng có từ khoá mạnh -> chuyển đến
                                 Thẻ (62,3%); kéo ngưỡng lên 0,7 thì đổi thành hỏi lại
  5. Khi hệ thống hỏi lại, bấm một trong ba lựa chọn: khách được chuyển đến
     đúng trợ lý của lựa chọn đó.
  6. Xem bảng đánh giá rồi đổi mô hình giữa MNB, SVM và Random Forest để dự
     đoán lại câu vừa hỏi. Kéo thanh ngưỡng để thử quyết định ở mức tin cậy khác.
  7. Bảng "Nhật ký điều phối" ghi lại các câu đã hỏi trong buổi demo.

======================================================================
4. PHƯƠNG PHÁP
======================================================================

Dữ liệu
  - Giữ nguyên tập test chính thức (3.080 câu). Chỉ dùng tập test một lần để
    báo cáo kết quả cuối, không dùng để chọn mô hình hay ngưỡng.
  - Tách 15% tập train làm validation, phân tầng theo nhãn (seed 42):
    train 8.502 câu, validation 1.501 câu.
  - Từ vựng TF-IDF chỉ học trên phần dữ liệu huấn luyện của từng lần fit.

Xử lý văn bản (banking_router/text.py)
  - Chuẩn hoá Unicode NFKC, chữ thường, thống nhất dấu nháy.
  - Tách từ rút gọn: can't -> can not, won't -> will not, n't -> not, 'm, 're...
  - Thay ký hiệu tiền tệ bằng "currency" và số bằng "number".
  - Danh sách từ dừng tiếng Anh của scikit-learn, nhưng GIỮ LẠI từ phủ định
    (no, not, never...) và từ để hỏi (how, why, where...), vì chúng đổi nghĩa
    câu (ví dụ "card not working" khác "card working").

Thí nghiệm (banking_router/experiments.py)
  E1  Multinomial Naive Bayes làm mốc cơ sở; thử từ đơn / từ đơn + cụm 2 từ,
      alpha thuộc {0,03; 0,1; 0,3; 1}.
  E2  SVM tuyến tính, so sánh từ đơn với từ đơn + cụm 2 từ; thử bỏ / giữ từ
      dừng, C thuộc {0,3; 1; 3}.
  E3  Random Forest dùng khoảng n-gram của SVM tốt nhất. Mỗi tổ hợp 100 hoặc
      300 cây và 1 hoặc 2 mẫu tối thiểu mỗi lá được thử cả giữ và bỏ từ dừng.
      Chọn theo Macro-F1 validation trong 8 cấu hình Random Forest.
  E4  Hiệu chỉnh xác suất của mô hình được chọn (sigmoid, kiểm định chéo 5
      phần trên train), quét ngưỡng 0 -> 1, so sánh với "luôn chuyển tiếp".

Chỉ số
  - Accuracy và Macro-F1 cho bài toán nhận diện ý định.
  - Tỷ lệ chuyển sai = số yêu cầu chuyển sai trợ lý / số yêu cầu được tự động chuyển.
  - Tỷ lệ hỏi lại     = số yêu cầu phải hỏi lại / tổng số yêu cầu.
  - Ma trận nhầm lẫn để tìm các cặp ý định khó phân biệt.

Quy tắc chọn ngưỡng: ngưỡng nhỏ nhất trên validation sao cho tỷ lệ chuyển sai
<= 2% (để ít khách phải hỏi lại nhất mà vẫn đạt mục tiêu chất lượng).

======================================================================
5. KẾT QUẢ
======================================================================

So sánh mô hình (mô hình huấn luyện trên 85% train; thời gian = trung vị của
200 lần dự đoán 1 câu, 1 luồng CPU; thời gian dao động nhẹ giữa các lần chạy):

  Mô hình                  Val acc  Val F1  Test acc  Test F1  ms/câu
  E1 Naive Bayes           0,829    0,822   0,819     0,818    ~7,63
  E2 SVM từ đơn            0,897    0,894   0,892     0,892    ~1,14
  E2 SVM từ đơn + 2 từ     0,891    0,893   0,890     0,890    ~1,21
  E3 Random Forest         0,859    0,859   0,869     0,868    ~51,71

  - Mô hình được chọn (theo Macro-F1 validation): SVM tuyến tính C=1, từ đơn,
    giữ từ dừng.
  - Giữ từ dừng tốt hơn rõ rệt so với bỏ từ dừng (val F1 0,894 so với 0,862).
  - Thêm cụm 2 từ không cải thiện so với từ đơn ở E2.
  - E3 có 8 cấu hình. Với 300 cây, 1 mẫu/lá, giữ từ dừng đạt Macro-F1
    validation 85,88%, bỏ từ dừng đạt 83,97%.

Mô hình cuối (SVM đã hiệu chỉnh, huấn luyện lại trên toàn bộ 10.003 câu train):
  - Tập test: accuracy 0,901, Macro-F1 0,901.

Đánh đổi chuyển sai / hỏi lại:
                          Validation (1.501 câu)    Test (3.080 câu)
  Luôn chuyển tiếp        chuyển sai 4,60%          chuyển sai 3,70%
  Ngưỡng 0,48             chuyển sai 1,95%          chuyển sai 1,34%
                          hỏi lại 11,3%             hỏi lại 10,4%

  => Hỏi lại khoảng 1/10 khách hàng giúp giảm số yêu cầu chuyển sai từ 114
     xuống 37 (giảm khoảng 2/3).

Nhận xét thêm:
  - Mô hình sai ý định khoảng 9,9% số câu, nhưng chỉ 3,7% bị chuyển sai trợ lý,
    vì phần lớn cặp ý định hay bị nhầm thuộc cùng một trợ lý.
  - Các cặp hay nhầm nhất (4 câu mỗi cặp trên test):
      balance_not_updated_after_bank_transfer <-> pending_transfer,
      pending_top_up -> top_up_failed,
      why_verify_identity -> unable_to_verify_identity / verify_my_identity,
      fiat_currency_support -> exchange_via_app / supported_cards_and_currencies,
      virtual_card_not_working -> get_disposable_virtual_card.
  - Tỷ lệ chuyển đúng theo từng trợ lý trên test: Thẻ 97%, Nạp tiền 97%,
    Thanh toán 96%, Chuyển tiền 94,5%, Hoàn tiền 95%, Rút tiền mặt 95%,
    Ngoại tệ 94%, Tài khoản 98,5%.

Hình minh hoạ trong reports/figures/:
  model_comparison.png   so sánh Macro-F1 và thời gian dự đoán E1-E3
  threshold_val.png      chọn ngưỡng trên validation
  threshold_test.png     ngưỡng đã chọn áp dụng trên test
  confused_pairs.png     10 cặp ý định bị nhầm nhiều nhất
  agent_confusion.png    ma trận nhầm lẫn theo trợ lý

======================================================================
6. BẢNG ÁNH XẠ Ý ĐỊNH -> TRỢ LÝ
======================================================================

File data/routing_map.csv, gồm 4 cột: intent (nhãn gốc), intent_vi (tên tiếng
Việt), agent (mã trợ lý), agent_vi (tên trợ lý).

  card      Thẻ            21 ý định
  top_up    Nạp tiền       14 ý định
  transfer  Chuyển tiền    10 ý định
  account   Tài khoản      10 ý định
  payment   Thanh toán      9 ý định
  cash      Rút tiền mặt    7 ý định
  exchange  Ngoại tệ        4 ý định
  refund    Hoàn tiền       2 ý định

Một số ý định được xếp theo nội dung câu mẫu thay vì theo tên nhãn, ví dụ
apple_pay_or_google_pay và supported_cards_and_currencies thực chất hỏi về
nạp tiền nên thuộc trợ lý Nạp tiền. Khi khởi chạy, chương trình kiểm tra bảng
phủ đủ 77 ý định và báo lỗi nếu thiếu hoặc thừa.

======================================================================
7. CÁC QUYẾT ĐỊNH THIẾT KẾ
======================================================================

  - Mọi lựa chọn (mô hình, siêu tham số, bỏ/giữ từ dừng, ngưỡng) đều dựa trên
    validation; tập test chỉ dùng để báo cáo.
  - Hiệu chỉnh xác suất bọc cả pipeline TF-IDF + SVM, nên mỗi lượt kiểm định
    chéo học lại từ vựng riêng, không rò rỉ dữ liệu.
  - Sau khi chọn xong, mô hình được huấn luyện lại trên toàn bộ train
    (85% + 15%) để tận dụng dữ liệu; ngưỡng giữ nguyên giá trị đã chọn.
  - Thời gian dự đoán đo trên 1 luồng để so sánh công bằng (Random Forest chạy
    đa luồng cho 1 câu bị chậm đi vì chi phí điều phối luồng).
  - Bảng ánh xạ tách riêng trong file CSV để có thể sửa mà không đụng vào code.
  - Seed cố định (42): chạy lại cho cùng kết quả độ chính xác và ngưỡng.

======================================================================
8. HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN
======================================================================

  - Một số câu rất ngắn và mơ hồ vẫn được chuyển với độ tin cậy cao vì chứa từ
    khoá mạnh: "It's missing" -> lost_or_stolen_card (62,3%), "Why?" (65,5%).
    Trong 12 câu mơ hồ đã thử, 9 câu được hỏi lại đúng. Hướng cải thiện: luật
    hỏi lại cho câu quá ngắn, hoặc thêm đặc trưng n-gram ký tự.
  - TF-IDF theo từ không hiểu từ viết sai; câu "i lost my crad yesturday" đúng
    là nhờ từ "lost". Đặc trưng n-gram ký tự hoặc mô hình ngôn ngữ tiền huấn
    luyện sẽ chịu lỗi chính tả tốt hơn.
  - BANKING77 chỉ có tiếng Anh, mỗi câu một ý định; chưa xử lý câu có nhiều ý
    định hay hội thoại nhiều lượt.
  - Có 6 câu trùng giữa train và test trong dữ liệu gốc; giữ nguyên theo đề bài
    vì ảnh hưởng không đáng kể (6/3.080 câu).
  - Ngưỡng là một giá trị chung cho mọi ý định; có thể đặt ngưỡng riêng theo
    trợ lý nếu chi phí chuyển sai khác nhau.

======================================================================
9. THƯ VIỆN SỬ DỤNG
======================================================================

  scikit-learn 1.9.1   TF-IDF, Multinomial Naive Bayes, SVM, Random Forest, hiệu chỉnh
  numpy 2.5.3          tính toán mảng
  pandas 3.0.5         đọc và xử lý bảng dữ liệu
  matplotlib 3.11.2    vẽ hình báo cáo
  joblib 1.6.0         lưu và nạp mô hình
  fastapi 0.168.4      backend REST
  uvicorn 0.54.0       máy chủ chạy backend
  httpx 0.29.0         client cho test API
  streamlit 1.68.0     giao diện demo dự phòng
  altair 6.4.0         biểu đồ trong demo
  pytest 9.1.1         kiểm thử tự động
  ruff                 kiểm tra và định dạng code (công cụ phát triển)

======================================================================
10. NGUỒN DỮ LIỆU VÀ TÀI LIỆU THAM KHẢO
======================================================================

Dữ liệu
  BANKING77 - PolyAI, giấy phép CC BY 4.0.
  https://github.com/PolyAI-LDN/task-specific-datasets
  (thư mục banking_data/, file train.csv và test.csv)

Tài liệu
  [1] I. Casanueva, T. Temčinas, D. Gerz, M. Henderson, I. Vulić. Efficient
      Intent Detection with Dual Sentence Encoders. Proceedings of the 2nd
      Workshop on NLP for Conversational AI, ACL 2020. arXiv:2003.04807.
  [2] F. Pedregosa et al. Scikit-learn: Machine Learning in Python. Journal of
      Machine Learning Research 12, 2825-2830, 2011.
  [3] J. Platt. Probabilistic Outputs for Support Vector Machines and
      Comparisons to Regularized Likelihood Methods. Advances in Large Margin
      Classifiers, MIT Press, 1999.
  [4] C. K. Chow. On Optimum Recognition Error and Reject Tradeoff. IEEE
      Transactions on Information Theory 16(1), 41-46, 1970.

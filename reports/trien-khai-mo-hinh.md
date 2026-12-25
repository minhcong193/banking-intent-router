# Triển khai demo sau khi huấn luyện

## 1. Chuẩn bị gói mô hình

Gói dùng cho demo là `models/demo.joblib`. Gói chứa ba bộ điều phối MNB, SVM tuyến tính và Random Forest. Mỗi bộ điều phối có pipeline TF-IDF, bộ phân loại, bảng ánh xạ 77 ý định sang 8 trợ lý và ngưỡng tin cậy riêng. Hai bảng đánh giá cũng được lưu trong gói để giao diện có thể hiển thị lại đúng kết quả của lần huấn luyện đó.

Nếu đã huấn luyện trên máy khác, chép gói vào thư mục `models/` trong cùng phiên bản mã nguồn trên máy triển khai. File `models/router.joblib` của các phiên bản trước chỉ chứa một bộ điều phối và vẫn dùng được cho lệnh dự đoán cũ.

Để chạy lại cả 28 cấu hình, bấm **Huấn luyện lại** trong mục **Kết quả thực nghiệm** của demo web. Khi hoàn tất, trang nạp lại bảng điểm và mô hình. Cũng có thể chạy lệnh sau từ thư mục gốc để cập nhật gói demo, mô hình mặc định cho dòng lệnh, bảng CSV, kết quả JSON và các biểu đồ.

```sh
python -m banking_router.experiments
```

## 2. Khởi động

Trong môi trường Python của dự án, cài đúng phiên bản thư viện và khởi động máy chủ.

```sh
python -m pip install -r requirements.txt
python -m api
```

Mở [giao diện demo](http://localhost:8000). Backend kiểm tra và nạp gói khi khởi động. Nếu gặp lỗi quyền đọc, kiểm tra quyền của tài khoản chạy demo trong phần **Properties → Security** của `models/demo.joblib` trên Windows, sau đó bấm **Thử lại**.

Khi gói bị thiếu hoặc hỏng, backend chạy huấn luyện trong nền, hiển thị tiến độ và lưu gói mới. Bước này cần `data/raw/train.csv`, `data/raw/test.csv`, `data/routing_map.csv` và quyền ghi vào `models/`. Với gói đầy đủ, chỉ cần quyền đọc gói để dự đoán.

Nếu thay gói khi máy chủ đang chạy, khởi động lại máy chủ để nạp phiên bản mới. Giao diện Streamlit dự phòng dùng cùng gói và có thể mở bằng `python -m streamlit run app/streamlit_app.py`.

## 3. Đọc bảng đánh giá và chọn mô hình

Bảng chính hiển thị Accuracy và Macro-F1 trên validation và test, cùng trung vị thời gian dự đoán một câu. Bốn dòng tương ứng với MNB, SVM từ đơn, SVM từ đơn kết hợp cụm hai từ và Random Forest. Các số liệu này thuộc các pipeline được huấn luyện trên 85% tập train. Mở **Tất cả cấu hình trên validation** để xem kết quả của 28 cấu hình (8 MNB, 12 SVM và 8 Random Forest).

Ở lần chạy này, cả 8 cấu hình Random Forest đều dùng TF-IDF từ đơn. Bảng chi tiết cho phép so sánh giữ và bỏ từ dừng cho từng tổ hợp 100 hoặc 300 cây và 1 hoặc 2 mẫu tối thiểu mỗi lá. Demo nạp cấu hình giữ từ dừng, 300 cây, tối thiểu 1 mẫu mỗi lá (Macro-F1 validation **85,88%**, ngưỡng điều phối **0,28**).

Để kiểm tra kết quả sau khi bấm huấn luyện lại, mở bảng chi tiết và tìm hai dòng Random Forest có 300 cây, tối thiểu 1 mẫu mỗi lá. Trong lần chạy này, cột Macro-F1 validation hiển thị **85,88%** cho dòng giữ từ dừng và **83,97%** cho dòng bỏ từ dừng. Sau bước học lại trên 10.003 câu, bộ điều phối Random Forest đạt **87,28% Macro-F1 trên test**.

Trong **Cấu hình dự đoán**, chọn mô hình muốn dùng rồi nhập câu tiếng Anh hoặc bấm một câu mẫu. Cấu hình trong từng họ được chọn theo Macro-F1 validation. Bộ điều phối triển khai được huấn luyện lại trên toàn bộ 10.003 câu train với ngưỡng đã chọn riêng cho từng mô hình. MNB và SVM dùng xác suất hiệu chỉnh sigmoid qua kiểm định chéo 5 phần. Random Forest dùng phân phối xác suất trung bình của các cây trong cấu hình đã chọn.

Khi đổi mô hình, giao diện web đặt lại ngưỡng theo mô hình vừa chọn và dự đoán lại câu gần nhất. Có thể kéo thanh ngưỡng để thử quyết định chuyển tiếp hoặc hỏi lại cho cùng câu.

## 4. Kiểm tra qua API

| Phương thức | Đường dẫn | Kết quả |
| --- | --- | --- |
| GET | `/api/training` | Trạng thái `loading`, `training`, `ready` hoặc `error` kèm thông báo |
| POST | `/api/training` | Thử lại sau lỗi hoặc trả về trạng thái hiện tại |
| GET | `/api/experiments` | Danh sách mô hình, ngưỡng của từng mô hình và hai bảng đánh giá |
| POST | `/api/experiments` | Chạy lại thực nghiệm trong nền, cập nhật gói mô hình và báo cáo |
| POST | `/api/route` | Ba ý định có điểm cao nhất và quyết định điều phối theo mô hình đã chọn |

Khi trạng thái là `ready`, mở [tài liệu API](http://localhost:8000/docs), chọn **POST /api/route**, bấm **Try it out** và gửi nội dung sau.

```json
{"text": "I lost my card", "model": "random_forest"}
```

Trường `model` nhận `naive_bayes`, `linear_svm` hoặc `random_forest`. Bỏ qua trường này để dùng mô hình mặc định. Bỏ qua `threshold` để dùng ngưỡng riêng của mô hình. Với gói đã kiểm tra trên BANKING77, ví dụ trên trả về `best.intent` bằng `lost_or_stolen_card`, `action` bằng `route` và `threshold` bằng `0.28`.

# Ghi chú cho phần chuẩn hóa dữ liệu

## Rà soát nhãn của BANKING77

Qua rà soát một số mẫu, có những nhãn gốc lệch với ý định thể hiện trong câu hỏi. Bốn ví dụ dưới đây minh họa vấn đề. Nhãn đề xuất dựa trên nội dung câu và dùng để thảo luận trong báo cáo.

| Câu hỏi gốc | Nhãn gốc | Nhãn đề xuất | Căn cứ |
| --- | --- | --- | --- |
| `WHAT CAN I DO AFTER THE CARD MISSING` | `activate_my_card` | `lost_or_stolen_card` | Khách hỏi cần làm gì khi mất thẻ. [Test, dòng 2858](../data/raw/test.csv#L2858) |
| `Where do I find the exchange rate?` | `exchange_charge` | `exchange_rate` | Khách hỏi xem tỷ giá ở đâu. [Test, dòng 2769](../data/raw/test.csv#L2769) |
| `how many transactions can i make with a disposable card` | `get_disposable_virtual_card` | `disposable_card_limits` | Khách hỏi giới hạn số giao dịch của thẻ dùng một lần. [Test, dòng 2643](../data/raw/test.csv#L2643) |
| `Card payment has be declined.` | `reverted_card_payment?` | `declined_card_payment` | Dù câu có lỗi ngữ pháp, từ “declined” cho thấy thanh toán đã bị từ chối. [Train, dòng 6810](../data/raw/train.csv#L6810) |

## Đoạn có thể đưa vào báo cáo

> Dự án giữ nguyên các mẫu và nhãn gốc của BANKING77 để đánh giá trên tập test chính thức. Bước chuẩn hóa chỉ áp dụng lên văn bản đầu vào khi tạo đặc trưng TF-IDF. Qua rà soát một số mẫu, nhóm ghi nhận trường hợp nội dung hỏi về mất thẻ, tỷ giá hoặc giới hạn giao dịch nhưng được gán nhãn khác. Vì các chỉ số được tính theo nhãn gốc, các trường hợp này có thể ảnh hưởng đến kết quả đánh giá. Những ví dụ trên chỉ minh họa vấn đề và chưa cho phép ước lượng tỷ lệ lỗi nhãn của toàn bộ bộ dữ liệu.

# Các nghiên cứu dùng GMDCSA-24

Các số dưới đây do tác giả báo cáo **trên GMDCSA-24**, không phải do nhóm chạy lại. Cột F1 giữ cách gọi của từng bài; không mặc định tất cả đều tương đương F1 lớp Fall hoặc cùng cách gộp điểm.

| Nghiên cứu | Phương pháp | Kết quả báo cáo | Giao thức và lưu ý |
|---|---|---|---|
| [Alam và cộng sự (2026)](https://www.mdpi.com/2078-2489/17/10/976), Bảng 8 | YOLO12n, MediaPipe và luật tư thế/chuyển động | Accuracy 90,63%; Recall Fall 88,61%; F1 90,32% | Đánh giá 160 clip (79 Fall, 81 ADL). Ngưỡng được chọn thực nghiệm trên GMDCSA-24, không phải Nested LOSO. |
| [Longarini và cộng sự (2025)](https://hdl.handle.net/11566/355417), Bảng III | BiLSTM trên keypoints và đặc trưng tư thế/chuyển động | Accuracy 91,17%; F1 91,11%. BiLSTM chỉ dùng keypoints đạt 85,29% Accuracy. | Trích dẫn bộ dữ liệu v2.0; chia train/val/test 70/10/20 và không nêu rõ có tách người giữa các tập. |
| [Pham và Ninh (2025)](https://doi.org/10.31130/ud-jst.2025.23(9D).568E), Bảng 1 và 3 | ST-GCN nhẹ và chưng cất tri thức | F1 mô hình nhỏ: 86,00% nếu train riêng, 90,69% nếu chưng cất; teacher: 93,02% | Chia theo người, nhưng bài báo cáo 162 mẫu, khác 160 clip trong manifest nhóm. |
| [Yu và cộng sự (2025)](https://doi.org/10.1016/j.pmcj.2025.102016), tóm tắt | TCN + Transformer Encoder (TCNTE) | Accuracy 92,99% | Tóm tắt ghi cross-validation, chưa đủ chi tiết để xác nhận cách giữ người giống thí nghiệm nhóm. |

**Cách dùng trong báo cáo:** Dẫn các bài như mốc tham khảo cho phương pháp phân tích chuyển động hoặc ST-GCN nhẹ. Chỉ so sánh trực tiếp [các cấu hình của nhóm](../../README.md#kết-quả-chính) trong giao thức đã ghi; không kết luận hơn hay kém các bài trên chỉ từ điểm công bố.

# Cài đặt mạng và đặc trưng

- [`features.py`](features.py): chuẩn hóa pose, tạo đặc trưng tư thế, chuyển động và thống kê SVM.
- [`models.py`](models.py): đồ thị 33 mốc, các khối ST-GCN và tổng hợp theo thời gian.
- [`training.py`](training.py): mã nghiên cứu thành phần gốc. Bảng chính dùng [mã chạy theo giao thức đã lưu](../../research07/README.md).

Suy luận sử dụng [requirements ở thư mục gốc](../../requirements.txt), không dùng môi trường huấn luyện lịch sử để mở `joblib`.

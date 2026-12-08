# Quy tắc làm việc

- `main` là mã nguồn nộp của nhóm. Giữ tên mô hình, giao thức và kết quả nhất quán với báo cáo; không đưa phân công cá nhân vào bản nộp. Giữ mã ứng dụng trong `demo_app/` và tách kết quả demo khỏi bảng chính.
- Giữ nguyên nguồn dữ liệu, hash đầu vào, các fold và checkpoint đã công bố. Không commit video gốc, môi trường hoặc log nội bộ.
- Không dùng kiểm tra ngoài để chọn epoch, siêu tham số hoặc ngưỡng. Đánh giá theo chủ thể; không gộp năm seed thành số mẫu độc lập.
- Chạy `python scripts/check_repository.py` và `python -m models.full_clip.inference` trước khi bàn giao thay đổi. Dùng lịch sử Git để đối chiếu phương án cũ.

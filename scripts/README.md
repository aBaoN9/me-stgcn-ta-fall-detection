# Kiểm tra

- `python scripts/check_repository.py`: kiểm tra SHA-256 đầu vào và checkpoint, kiểm số mẫu/nhãn/nhóm/seed, ngưỡng, tái tính các chỉ số và kiểm liên kết tài liệu.
- `python scripts/training_inputs.py --input-root data/gmdcsa24`: kiểm tra trực tiếp bốn tệp pose/đặc trưng/manifest/fold. `--download` chỉ lấy những tệp thiếu từ commit nguồn, không ghi đè.

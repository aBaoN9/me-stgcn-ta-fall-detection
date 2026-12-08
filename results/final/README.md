# Bằng chứng thực nghiệm

- **Bảng 4.3 và 4.8:** bốn mô hình trong [dự đoán đợt chính](primary_predictions.csv); `velocity_central` lọc từ [đợt mở rộng](velocity_predictions.csv). [Giao thức chính](primary_protocol.json) và [mở rộng](extended_protocol.json) lưu cấu hình, hash và seed. Chạy `python scripts/check_repository.py` để tái tính Bảng 4.3 và ROC-AUC theo nhóm chủ thể, không cần huấn luyện lại.
- **Bảng 4.4:** so sánh nhóm đầu vào ba/tám kênh và tổng hợp trung bình/chú ý; cắt đoạn khi huấn luyện. Đây là thí nghiệm riêng với ba seed. [Mã notebook lưu theo commit](https://github.com/aBaoN9/me-stgcn-ta-fall-detection/blob/f717205/notebooks/07-component-ablation.ipynb), [số liệu gốc](https://github.com/aBaoN9/me-stgcn-ta-fall-detection/blob/f717205/results/component_ablation/seed_mean_std.csv). Khi giữ tổng hợp trung bình, Accuracy từ 84,58% lên 89,38%; chưa thấy chú ý cải thiện ổn định.
- **Bảng 4.7:** nhóm chuyển thể ba kiến trúc để kiểm tra trên cùng 160 clip, Nested LOSO, seed 42/142/242. [Mã và kết quả lưu theo commit](https://github.com/aBaoN9/me-stgcn-ta-fall-detection/tree/fa3c9d6fe92c262490f0f05492d3039a6f2623d2). Mốc ME-STGCN-TA được chạy lại trong đợt này, không thay bảng năm seed.
- **Bảng 4.10:** [tổng hợp URFD](urfd_summary.csv), [từng clip](urfd_per_clip.csv), [nguồn và cấu hình](urfd_sources.json). Chỉ là khảo sát độ bền, dùng ba checkpoint ME-STGCN-TA và một số clip đã chọn, không phải tập xác nhận độc lập. Ca tối, che hoặc ghép không phải dữ liệu nhiều người thật.

| Đối chiếu bổ sung | Accuracy (%) | Độ nhạy (%) | Độ đặc hiệu (%) | F1 ngã (%) |
|---|---:|---:|---:|---:|
| ME-STGCN-TA | 88,96 ± 2,19 | 90,30 | 87,65 | 88,99 |
| CascadeFormer | 86,67 ± 1,57 | 89,45 | 83,95 | 86,91 |
| Hyper-GCN | 87,29 ± 1,57 | 88,61 | 86,01 | 87,29 |
| ProtoGCN | 86,88 ± 2,72 | 90,72 | 83,13 | 87,17 |

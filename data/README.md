# GMDCSA-24 v2.1

160 clip, gồm 79 clip ngã và 81 clip sinh hoạt (ADL), chia theo bốn nhóm chủ thể. Bộ trong Git là dữ liệu dẫn xuất từ [v2.1](https://doi.org/10.5281/zenodo.13354453), không có video gốc. Xem [điều kiện sử dụng](../NOTICE.md) và [notebook trích xuất](../notebooks/README.md).

| Tệp | Nội dung |
|---|---|
| [Pose](gmdcsa24/gmdcsa24_pose_32.npz) | Tensor `(160,32,33,4)` gồm x/y/z/visibility, mặt nạ và ID |
| [Đặc trưng lưu trữ](gmdcsa24/gmdcsa24_features_32.npz) | Đặc trưng dẫn xuất và thời lượng; bộ tải tái tạo đầu vào riêng cho mỗi mô hình |
| [Manifest](gmdcsa24/gmdcsa24_pose_manifest.csv) | Nhãn, người, ID và chất lượng pose; đường dẫn Kaggle chỉ dùng truy vết |
| [Chia theo chủ thể](gmdcsa24/gmdcsa24_cross_subject_folds.csv) | ID và vai trò trong bốn outer fold |
| [Hash và xuất xứ](gmdcsa24/input_manifest.json) | Kích thước và SHA-256 của bốn đầu vào |

Từ thư mục gốc: `python scripts/training_inputs.py --input-root data/gmdcsa24`. Bốn tệp dùng chung cho tái lập, không cần đổi tên, mở rồi lưu lại CSV hoặc tải lại video.

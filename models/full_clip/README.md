# Năm checkpoint phân loại toàn clip

| Vai trò | File | Mô hình học từ gì và cấu hình thay đổi thế nào |
|---|---|---|
| Đối chứng 1 | [Motion-SVM](motion_svm.joblib) | SVM nhân RBF trên 49 thống kê tư thế và chuyển động; không học trực tiếp chuỗi theo thứ tự. Đầu ra là điểm hàm quyết định, không phải xác suất. Ngưỡng ngã `0`. |
| Đối chứng 2 | [Vanilla ST-GCN](stgcn.pt) | Học chuỗi đồ thị 3 kênh: x, y tương đối và visibility; lấy trung bình theo thời gian, không chú ý. Có cắt đoạn khi huấn luyện. |
| Đề xuất | [ME-STGCN-TA không cắt đoạn](no_crop.pt) | Thêm 5 kênh: vận tốc x/y của khớp, góc thân và dịch chuyển hông x/y; dùng chú ý thời gian. Sai phân lùi; không cắt theo thời gian khi huấn luyện. |
| Biến thể 1 | [ME-STGCN-TA cắt đoạn](a3.pt) | Giữ mạng 8 kênh, chú ý và sai phân lùi. Chỉ bật tăng cường cắt đoạn theo **thời gian** khi huấn luyện, không phải crop người trong ảnh. |
| Biến thể 2 | [ME-STGCN-TA cắt đoạn + sai phân trung tâm](velocity_central.pt) | Giữ cách cắt đoạn và kiến trúc của biến thể 1. Hai kênh vận tốc dùng mốc trước và sau ở giữa chuỗi, sai phân một phía ở hai đầu. Sáu kênh khác giữ nguyên. |

Bốn mạng dùng ngưỡng điểm Softmax lớp ngã `0.5`; lớp `0` là ADL, lớp `1` là ngã. Khi suy luận, **cả năm dùng toàn clip**. Xem [bảng kết quả Nested LOSO năm seed](../../README.md#kết-quả-chính). Kết quả đó dùng checkpoint giữ riêng người theo từng fold, không phải kết quả kiểm định của các file ở đây.

Các file ở đây được huấn luyện lại trên đủ 160 clip GMDCSA-24, seed 42, để làm nguyên liệu demo. Metadata cạnh mỗi file lưu SHA-256. `motion_svm.joblib` là định dạng có khả năng thực thi khi nạp: chỉ nạp file từ repo/commit tin cậy, không nhận checkpoint tùy ý qua upload.

## Dùng trong mã

Từ thư mục gốc repo, chạy `python -m models.full_clip.inference` để kiểm tra nạp và suy luận cả năm trên một pose mẫu có sẵn trong dữ liệu repo. Môi trường xác minh: PyTorch 2.11, scikit-learn 1.8.0, NumPy, pandas và joblib; dùng đúng phiên bản scikit-learn cho file SVM.

```python
from models.full_clip.inference import load_model, classify

model = load_model("velocity_central")
result = classify(model, pose, detected, duration_seconds)
```

`pose` là mảng hữu hạn `(32, 33, 4)`, theo thứ tự x, y, z, visibility của MediaPipe, sau khi điền pose thiếu và lấy mẫu đều toàn clip. `detected` là mặt nạ `(32,)` **trước khi điền**, ở các vị trí lấy mẫu. `duration_seconds` là số khung chia FPS danh định. Bộ tải tạo đúng 49 thống kê hoặc 3/8 kênh tùy cấu hình, gồm sai phân riêng cho `velocity_central`. Kết quả gồm `label`, `score`, `score_type` và `threshold`. Hai loại score không cùng thang; điểm softmax cũng chưa hiệu chuẩn.

## Chạy từ video

Đây là công cụ dòng lệnh, không cần ứng dụng. Dùng `.venv` đã cài requirements gốc và chạy tại thư mục repo:

```powershell
.\.venv\Scripts\python -m pip install -r requirements-video.txt
New-Item -ItemType Directory -Force .runtime | Out-Null
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task" -OutFile ".runtime/pose_landmarker_full.task"
.\.venv\Scripts\python -m models.full_clip.video "duong-dan-den-clip.mp4" --pose-model .runtime/pose_landmarker_full.task --model all
```

Trình chạy kiểm SHA-256 của asset, trích pose một người, điền thiếu và lấy mẫu trước khi gọi cùng bộ suy luận. Mặc định từ chối khi pose trực tiếp dưới 50% khung hoặc dưới 16/32 mốc lấy mẫu. Đây là quy tắc của khảo sát URFD, chưa được xác nhận là ngưỡng tối ưu. `--urfd-rgb` chỉ dùng cho video ghép chiều sâu ở trái và RGB ở phải của URFD, không dùng cho video thường. Không gửi clip lên máy chủ; không theo dõi định danh nhiều người hoặc sinh điểm ngã theo từng khung.

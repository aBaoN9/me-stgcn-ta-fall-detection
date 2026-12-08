# Demo phân tích video

Demo cục bộ của nhóm để phân loại **toàn bộ clip một người**; không báo thời điểm ngã, không hỗ trợ camera trực tiếp và không dùng như hệ thống cảnh báo.

| Phần | Nội dung |
| --- | --- |
| `frontend/` | React + TypeScript + Vite; video, overlay, biểu đồ, công thức, lịch sử và đánh giá ngoài |
| `backend/` | FastAPI; đọc video, MediaPipe Pose, kiểm tra độ phủ và suy luận |
| `samples/` | Danh mục 31 clip mẫu và [nguồn, giấy phép](samples/NOTICE.md) |
| `experiments/` | [Kết quả theo clip](experiments/external_evaluation.json) và SHA-256 của video, checkpoint và asset pose |

## Chạy trên Windows

Yêu cầu Python 3.11 và Node.js 22. Tại thư mục `demo_app/` trong bản clone:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
powershell -ExecutionPolicy Bypass -File .\setup_samples.ps1
Push-Location frontend
npm.cmd ci
npm.cmd run build
Pop-Location
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

Mở <http://127.0.0.1:8783>. Dừng bằng `Ctrl+C`. Đổi cổng bằng `.\run.ps1 -Port 8784` khi cần. `setup_samples.ps1` tải gói clip ở GitHub Releases và MediaPipe Pose Landmarker Full v1 từ Google, rồi kiểm SHA-256. Demo dùng trực tiếp năm checkpoint trong `../models/`; không cần tải bộ dữ liệu gốc hay huấn luyện lại. Để dùng môi trường đã cài, đặt `DEMO_PYTHON` thành đường dẫn tới `python.exe`. Khi phát triển frontend, giữ API tại cổng `8783` và chạy `npm.cmd run dev` bên trong `frontend/`.

## Clip và quyền sử dụng

- **Ngã ngang xuống giường:** `S4_FALL_05` (Subject 4, Fall, `05.mp4`).
- **Tập thể dục trong phòng:** `S3_ADL_06` (Subject 3, ADL, `06.mp4`).
- **Cảnh không có người:** dùng 4 giây vùng nền góc trái của `S3_ADL_06` để kiểm thử trường hợp thiếu pose. Không phải mẫu ADL mới.

Hai clip có người trích từ GMDCSA-24 v2.1, Ekram Alam, [DOI 10.5281/zenodo.13354453](https://doi.org/10.5281/zenodo.13354453), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Bản demo đã bỏ âm thanh, giảm kích thước video và đổi sang 30 FPS; mẫu thiếu pose còn được cắt vùng nền. Hai clip có người thuộc bộ dữ liệu đã dùng huấn luyện lại checkpoint, nên chỉ minh họa thao tác, không dùng để khẳng định độ chính xác ngoài mẫu.

Ba nguồn ngoài gồm 8 clip CAUCAFall, 12 clip URFD và 8 clip State-to-Fall + ADL. Xem [ghi công và xử lý video](samples/NOTICE.md).

## Đánh giá ngoài

Tab **Đánh giá ngoài** hiển thị số clip đúng trên số clip đã chọn, lỗi bỏ sót, lỗi báo nhầm, độ phủ pose và dự đoán từng clip của năm mô hình.

| Bộ clip | Ngã + ADL | Motion-SVM | Vanilla ST-GCN | `no_crop` | `a3` | `velocity_central` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CAUCAFall | 4 + 4 | 6/8 | 4/8 | 4/8 | 5/8 | 5/8 |
| URFD, góc ngang (`cam0`) | 4 + 4 | 7/8 | 6/8 | 8/8 | 6/8 | 7/8 |
| URFD, góc trần (`cam1`) | 4 + 0 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| State-to-Fall + ADL | 4 + 4 | 8/8 | 7/8 | 8/8 | 8/8 | 8/8 |

Đây không phải kết quả toàn bộ dataset và không thay bảng Nested LOSO trên GMDCSA-24 của báo cáo. Bốn clip ngã URFD góc trần là cùng bốn sự kiện ngã có ở góc ngang. Phép thử không có ADL góc trần, nên chưa đánh giá được báo nhầm ở góc đó hay kết luận góc nào tốt hơn nói chung.

Cả 8 clip CAUCAFall đọc được và qua ngưỡng pose. Cả năm mô hình bỏ sót `FallBackwardsS2` dù 32/32 mốc lấy mẫu đều có pose trực tiếp. Có pose không bảo đảm các khớp đều chính xác. Các clip khác nhau cả về góc nhìn, ánh sáng, che khuất và động tác; phép thử này chưa cô lập nguyên nhân lỗi.

Chạy lại bảng bằng `.\.venv\Scripts\python.exe -m backend.evaluate_samples`. Giữ nguyên checkpoint, ngưỡng và pipeline; không chọn siêu tham số từ các kết quả này.

Trên AMD Ryzen 7 5700U, thử lại clip `fall` (222 khung, 7,4 giây, 30 FPS) khi checkpoint đã nạp: API trả kết quả trong 6,51–7,12 giây; phần xử lý backend đạt khoảng 33–35 khung/giây. Đây là thông lượng xử lý tệp, không phải độ trễ báo ngã từ camera trực tiếp.

## Dữ liệu và giới hạn

- Mỗi lượt phân tích trích một chuỗi pose. Năm cấu hình dùng cùng pose và mặt nạ; `sample_track` và `classify` của bản nộp giữ nguyên. Motion-SVM dùng ngưỡng margin `0`; bốn mạng dùng ngưỡng Softmax lớp ngã `0.5`. Điểm không phải xác suất đã hiệu chuẩn.
- Cần pose trực tiếp ở tối thiểu 50% khung giải mã và 16/32 mốc lấy mẫu. Overlay phân biệt trực tiếp, nội suy và thiếu ở biên. Biểu đồ lấy từ đúng 32 mốc đầu vào; thời gian theo video, khoảng sai phân theo thời lượng danh định chia 31. Nếu ở ngoài vùng phát hiện, giá trị điền ở biên chỉ xuất hiện trong đặc trưng của mô hình, không vẽ khung xương ước đoán ở đó.
- Video tối đa 50 MB, 60 giây, 60 FPS và Full HD. MP4 H.264 với FPS cố định là lựa chọn tương thích nhất. Dùng cục bộ trên `127.0.0.1`, không đặt sau một URL công khai.
- Upload chỉ ở tệp tạm trong lúc xử lý; lịch sử trong trình duyệt lưu tên, thời gian, cấu hình, kết quả và độ phủ, không lưu nội dung video. Bản ghi clip mẫu có thể phát lại vì clip vẫn còn trong `samples/`.

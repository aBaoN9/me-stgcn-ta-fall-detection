# Hệ thống nhận diện té ngã trong nhà bằng phân tích chuyển động người

Báo cáo cuối kì học phần Thị giác máy tính. Nhóm phân loại **toàn bộ clip một người** thành té ngã hoặc hoạt động sinh hoạt hằng ngày (ADL) từ khung xương MediaPipe. Kho này chứa mã nguồn, dữ liệu pose dẫn xuất, kết quả và năm checkpoint; không chứa ứng dụng hoặc video gốc.

## Chạy thử mô hình

Tại thư mục gốc, dùng Python 3.11 trong môi trường riêng:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python scripts/check_repository.py
.\.venv\Scripts\python -m models.full_clip.inference
```

Trên Linux/macOS, thay `.\.venv\Scripts\python` bằng `.venv/bin/python`. Lệnh cuối kiểm tra suy luận cả năm checkpoint trên một clip pose có sẵn, không cần tải video, MediaPipe hay huấn luyện lại. Xem [cách đưa video riêng vào bộ suy luận](models/full_clip/README.md#chạy-từ-video) và [hướng dẫn thực nghiệm](research07/README.md).

## Phương pháp và dữ liệu

```mermaid
flowchart TD
    A["GMDCSA-24 v2.1: 160 clip, 79 ngã, 81 ADL, 4 nhóm chủ thể"] --> B["MediaPipe Pose: 33 mốc, lưu mặt nạ phát hiện trực tiếp"]
    B --> C["Xử lý pose thiếu, lấy 32 mốc, chuẩn hóa theo hông và thân"]
    C --> S["49 thống kê chuyển động → Motion-SVM"]
    C --> G["3 kênh tư thế → Vanilla ST-GCN"]
    C --> M["8 kênh tư thế và chuyển động → ME-STGCN-TA có chú ý"]
    M --> V["Không cắt đoạn / Cắt đoạn khi huấn luyện / Cắt đoạn + sai phân trung tâm"]
    S --> R["Kết quả toàn clip: Ngã hoặc ADL"]
    G --> R
    V --> R
    R --> E["Đánh giá theo chủ thể: Nested LOSO, 5 seed"]
```

Thông tin chi tiết: [dữ liệu](data/README.md) · [phương pháp](docs/methodology.md) · [checkpoint](models/full_clip/README.md).

## Kết quả chính

Bảng 4.3 của báo cáo: trung bình ± độ lệch chuẩn mẫu (%) qua seed `42`, `142`, `242`, `342`, `442`. Mỗi lượt giữ riêng một nhóm chủ thể để kiểm tra ngoài. BA là trung bình của độ nhạy và độ đặc hiệu.

| Vai trò | Mô hình | Accuracy | BA | Độ nhạy | F1 ngã |
|---|---|---:|---:|---:|---:|
| Đối chứng 1 | Motion-SVM | 85,00 ± 0,00 | 85,04 ± 0,00 | 88,61 ± 0,00 | 85,37 ± 0,00 |
| Đối chứng 2 | Vanilla ST-GCN | 84,38 ± 1,59 | 84,41 ± 1,64 | 87,59 ± 5,69 | 84,63 ± 2,20 |
| Đề xuất | ME-STGCN-TA không cắt đoạn (`no_crop`) | 87,13 ± 2,48 | 87,19 ± 2,47 | 92,15 ± 3,28 | 87,62 ± 2,25 |
| Biến thể 1 | ME-STGCN-TA cắt đoạn (`a3`) | 89,50 ± 1,90 | 89,55 ± 1,90 | 93,42 ± 2,74 | 89,78 ± 1,87 |
| Biến thể 2 | ME-STGCN-TA cắt đoạn + sai phân trung tâm (`velocity_central`) | 91,00 ± 0,95 | 91,04 ± 0,94 | 93,92 ± 2,26 | 91,16 ± 0,87 |

`velocity_central` có BA cao nhất **trong năm cấu hình được trình bày**, hơn bản chỉ cắt đoạn 1,49 điểm phần trăm, tăng ở bốn trên năm seed. Năm seed dùng lại cùng 160 clip. Việc chọn biến thể trên bộ dữ liệu này chưa xác nhận mức cải thiện trên tập độc lập. Các checkpoint được huấn luyện lại trên toàn bộ 160 clip và **không** phải trọng số từng fold dùng để tính bảng.

[Bằng chứng, ROC-AUC, đối chiếu bổ sung và khảo sát URFD](results/final/README.md).

## Cấu trúc mã nguồn

| Thư mục | Nội dung |
|---|---|
| [`data/`](data/README.md) | Dữ liệu pose dẫn xuất, nhãn, chia theo chủ thể và mã kiểm tra SHA-256 |
| [`notebooks/`](notebooks/README.md) | Notebook tái tạo pose từ dữ liệu nguồn |
| [`research07/`](research07/README.md) | Mã huấn luyện và tính lại chỉ số cho hai đợt Nested LOSO |
| [`training/`](training/README.md) | Mã mạng và đặc trưng mà bộ suy luận sử dụng |
| [`models/`](models/README.md) | Năm checkpoint, SHA-256, bộ nạp và công cụ phân loại clip |
| [`results/`](results/README.md) | Giao thức và dự đoán kiểm tra ngoài dùng để kiểm chứng bảng kết quả |
| [`scripts/`](scripts/README.md) | Kiểm tra bản nộp và xác minh dữ liệu đầu vào |
| [`docs/`](docs/README.md) | Phương pháp, phạm vi kết luận và nguồn tham khảo |

Xem [điều kiện sử dụng](NOTICE.md). Kết quả đánh giá phân loại toàn clip không đại diện cho hiệu quả cảnh báo camera trực tiếp.

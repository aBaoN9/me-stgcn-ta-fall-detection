# ME-STGCN-TA — Phát hiện té ngã từ khung xương

Dự án nghiên cứu phân loại video một người thành **té ngã (Fall)** hoặc **hoạt động hằng ngày (ADL)**. Hệ thống dùng MediaPipe Pose để trích xuất khung xương, sau đó phân tích tư thế và chuyển động theo thời gian.

[Kết quả chính](#kết-quả-chính) · [Dữ liệu](data/README.md) · [Phương pháp](#phương-pháp-và-dữ-liệu) · [Benchmark bổ sung](#benchmark-backbone-bổ-sung) · [Bài báo cùng dataset](docs/research/gmdcsa24-literature.md) · [Chạy demo](#chạy-fallscope) · [Nhật ký](docs/nhat-ky/README.md)

## Kết quả chính

**GMDCSA-24 v2.1:** 160 clip (79 Fall, 81 ADL theo manifest), 4 người. Đánh giá phân loại **cả clip** trên CPU với Nested LOSO: mỗi lượt giữ riêng một người để test, chọn epoch hoặc siêu tham số chỉ trong dữ liệu của những người còn lại. Điểm là trung bình ± độ lệch chuẩn mẫu (%) qua 5 seed: `42`, `142`, `242`, `342`, `442`.

| Vai trò | Cấu hình | Accuracy | Balanced Accuracy | Recall Fall | F1 Fall |
|---|---|---:|---:|---:|---:|
| Baseline 1 | Motion-SVM (RBF, thống kê chuyển động) | 85,00 ± 0,00 | 85,04 ± 0,00 | 88,61 ± 0,00 | 85,37 ± 0,00 |
| Baseline 2 | Vanilla ST-GCN (3 kênh) | 84,38 ± 1,59 | 84,41 ± 1,64 | 87,59 ± 5,69 | 84,63 ± 2,20 |
| Đề xuất | ME-STGCN-TA A3 `no_crop` | 87,13 ± 2,48 | 87,19 ± 2,47 | 92,15 ± 3,28 | 87,62 ± 2,25 |
| Cải tiến 1 | A3 gốc: có crop theo thời gian | 89,50 ± 1,90 | 89,55 ± 1,90 | 93,42 ± 2,74 | 89,78 ± 1,87 |
| Cải tiến 2 | A3 có crop + `velocity_central` | **91,00 ± 0,95** | **91,04 ± 0,94** | **93,92 ± 2,26** | **91,16 ± 0,87** |

`no_crop` tắt cắt đoạn theo thời gian khi **huấn luyện**, không phải bỏ cắt vùng người trong ảnh. Cải tiến 1 dùng lại crop theo thời gian của A3 gốc. Cải tiến 2 giữ crop và đổi cách tính vận tốc khớp từ sai phân lùi sang sai phân trung tâm. Cả ba cấu hình giữ cùng kiến trúc A3.

`velocity_central` cao hơn A3 có crop **1,49 điểm phần trăm Balanced Accuracy**, và cao hơn ở **4/5 seed** trong lượt CPU mở rộng. Biến thể này được chọn từ một lượt khảo sát trên dữ liệu đã xem, chưa được xác nhận trên tập độc lập. Năm seed dùng lại cùng 160 clip; Motion-SVM cho cùng kết quả vì cấu hình này tất định với các split cố định.

### Checkpoint

| Cấu hình | File đã lưu trên máy của nhóm |
|---|---|
| Motion-SVM | `motion_svm.joblib` |
| Vanilla ST-GCN | `stgcn.pt` |
| A3 `no_crop` | `no_crop.pt` |
| A3 có crop | `a3.pt` |
| A3 + `velocity_central` (CPU) | `velocity_central.pt` |

Đã kiểm SHA-256 và nạp lại cả 5 file trên CPU. Đây là các bản train lại trên **toàn bộ 160 clip**, không phải checkpoint từng fold dùng để tính bảng điểm. Các file này chưa được đưa vào GitHub hay FallScope trong lần cập nhật tài liệu này; khi dùng `velocity_central` cần khớp cả bước tính vận tốc, không chỉ thay file `.pt`. [Xem nguồn kết quả và phạm vi kiểm tra](docs/nhat-ky/2026-12.md).

## Phương pháp và dữ liệu

![Quy trình và kiến trúc ME-STGCN-TA](docs/images/me-stgcn-ta-pipeline.png)

Video → MediaPipe Pose → mask/chuẩn hóa tư thế → 32 mốc thời gian, 33 khớp → đặc trưng v2 tám kênh → backbone → phân loại Fall/ADL. ME-STGCN-TA dùng các khối ST-GCN và chú ý thời gian; các backbone đối chứng dùng cùng dữ liệu và giao thức so sánh.

- **GMDCSA-24:** 160 clip, bốn subject, 79 Fall và 81 ADL. [Bốn input chuẩn và manifest](data/README.md) đã có trong repo; không cần video gốc để replay benchmark.
- **Nested LOSO:** bốn lượt giữ người riêng để test. Các lượt chia theo người bên trong tập train dùng để chọn epoch cho mạng hoặc siêu tham số cho SVM. Ngưỡng phân loại cố định là 0,5 cho mạng và margin 0 cho SVM.
- Mốc A3 nghiên cứu là `A3_motion_attention` của notebook 07, không đồng nhất với model triển khai từ notebook 06 hoặc biến thể cost-sensitive.

Chi tiết: [giao thức](docs/research-protocol.md), [kiểm chứng thành phần](docs/component-ablation.md), [kiểm chứng thời gian](docs/timing-ablation.md), [nguồn và điều kiện sử dụng](NOTICE.md).

## Benchmark backbone bổ sung

Đây là các đợt nghiên cứu riêng trên cùng 160 clip, Nested LOSO theo bốn người, ngưỡng 0,5, trung bình ± độ lệch chuẩn mẫu (%) qua **3 seed** `42`, `142`, `242`. Số **89,38%** của A3 ở bảng này thuộc đợt benchmark trước, không phải **89,50%** của A3 có crop trong bảng CPU 5 seed. So sánh backbone với A3 chạy cùng đợt, không xếp chung hai bảng.

<details>
<summary>Xem bảng benchmark 3 seed</summary>

| Mô hình | Trạng thái | Accuracy | Sensitivity | Specificity | F1 Fall |
|---|---|---:|---:|---:|---:|
| ![ME-STGCN-TA · A3](https://img.shields.io/badge/ME--STGCN--TA%20%C2%B7%20A3-DAFBE1?style=flat-square) | Đã nghiệm thu | 89,38 ± 2,50 | 92,41 ± 2,53 | 86,42 ± 2,47 | 89,57 ± 2,45 |
| TCN · Small v2 | Đã nghiệm thu | 91,04 ± 0,72 | 94,09 ± 2,64 | 88,07 ± 2,57 | 91,20 ± 0,75 |
| GRU · Small v2 | Đã nghiệm thu | 89,58 ± 1,57 | 91,14 ± 2,19 | 88,07 ± 1,89 | 89,62 ± 1,60 |
| CTR-GCN · Adapted | Đã nghiệm thu | 88,54 ± 2,01 | 89,03 ± 1,46 | 88,07 ± 2,57 | 88,48 ± 1,95 |
| SkateFormer · Adapted small | Đã nghiệm thu | 84,17 ± 1,30 | 84,81 ± 5,06 | 83,54 ± 2,57 | 84,05 ± 1,87 |
| CascadeFormer | Đã nghiệm thu | 86,67 ± 1,57 | 89,45 ± 1,93 | 83,95 ± 4,94 | 86,91 ± 1,11 |
| DHA-eGCN | Đã nghiệm thu | 83,33 ± 3,08 | 81,01 ± 8,30 | 85,60 ± 2,85 | 82,62 ± 4,00 |
| Hyper-GCN | Đã nghiệm thu | 87,29 ± 1,57 | 88,61 ± 5,06 | 86,01 ± 3,97 | 87,29 ± 1,86 |
| ProtoGCN | Đã nghiệm thu | 86,88 ± 2,72 | 90,72 ± 5,27 | 83,13 ± 0,71 | 87,17 ± 2,99 |

**Mốc so sánh:** Bốn dòng cuối là kết quả chọn lọc từ PR #6. A3 chạy lại cùng đợt đạt **88,96% Accuracy**; dùng mốc đó khi so bốn cấu hình này. Các đối chứng này dùng cho nghiên cứu, không đưa vào FallScope.

**Nguồn:** [Benchmark trước](results/backbone_benchmark/tung-skate-rtx3050-20261122-205954/README.md) · [Độ trễ forward GPU](results/backbone_benchmark/tung-skate-rtx3050-20261122-205954/comparison/comparison_latency.csv) · [Kết quả đầy đủ PR #6](https://github.com/aBaoN9/me-stgcn-ta-fall-detection/tree/fa3c9d6fe92c262490f0f05492d3039a6f2623d2/results/modern_benchmark_tung/tung-modern-20261127).

</details>

## Chạy FallScope

Phần này mô tả **demo hiện có**, không phản ánh danh sách checkpoint 5 seed ở trên. FallScope vẫn chạy local; model và ngưỡng triển khai không đổi.

Dùng **Python 3.11**, môi trường riêng và PyTorch CPU phù hợp; không cài đè CUDA/PyTorch hệ thống để chạy demo. Chi tiết cài đặt, xác minh asset và giới hạn ở [README FallScope](demo_streamlit/README.md).

```powershell
python -m venv .venv-streamlit
.venv-streamlit/Scripts/python -m pip install -r demo_streamlit/requirements.txt
.venv-streamlit/Scripts/python -m demo_streamlit.prepare_assets
./demo_streamlit/run.ps1
```

Mở `http://127.0.0.1:8501/`. Lệnh chuẩn bị asset tải MediaPipe full v1 và kiểm SHA-256; không tự train hoặc tải weights của model khác để thay thế.

**Thứ tự chọn model:** Motion-SVM · Base → ST-GCN · Base (3 kênh) → ME-STGCN-TA · A3 → TCN · Small v2 → GRU · Small v2 → CTR-GCN · Adapted → SkateFormer · Adapted small. Phiên mới mặc định chọn **A3**; hai baseline đứng đầu nhưng bị khóa suy luận do thiếu checkpoint.

- **Bên trái:** upload video một người, player và skeleton. Giới hạn 60 giây/50 MB; không hỗ trợ mọi kiểu timestamp/codec hoặc theo dõi danh tính nhiều người.
- **Bên phải:** model, Fall score, pose coverage, CPU forward latency và biểu đồ đồng bộ theo timestamp. **Phân tích trước rồi phát**, không phải livestream inference.
- **Điều khiển:** danh sách vùng score cao/ảnh bấm để tua, tiến độ/hủy, tóm tắt phiên và xuất HTML để in PDF, CSV, JSON.
- **Lịch sử opt-in:** chỉ ghi khi bấm lưu; mặc định báo cáo, video/skeleton cần bật riêng. Tối đa 20 phiên/250 MB, mở lại/xóa có xác nhận; SQLite chưa mã hóa/phân quyền nên chỉ dùng localhost.
- **Không có Accuracy live:** Fall score là softmax của cửa sổ, không phải xác suất đã hiệu chuẩn. Benchmark có nhãn hiển thị riêng; chưa xác lập Accuracy, detection delay hoặc false-alarm-rate cho video tải lên/sliding windows.

## Kiểm tra và chạy nghiên cứu

```powershell
python -B -X utf8 scripts/check_repository.py
.venv-streamlit/Scripts/python -B -X utf8 -m unittest discover -s demo_streamlit/tests -v
.venv-streamlit/Scripts/python -B -X utf8 -m unittest -v training.backbone_benchmark.test_benchmark training.backbone_benchmark.supplement.test_supplement training.backbone_benchmark.supplement.tools.test_monitor_windows training.backbone_benchmark.skate.test_skate
```

Checker giữ hash model, chín notebook cũ, một Word, dự đoán/aggregate thành phần–thời gian và liên kết tài liệu. Bộ test demo kiểm thứ tự/switch model, baseline thiếu weights, hash/split, cửa sổ nhân quả, lịch sử/báo cáo/hủy và replay một mẫu held-out qua mỗi checkpoint trong 60 fold. Đây là kiểm tra phần mềm, không thay full train hoặc đánh giá ngoài miền.

Muốn chạy thí nghiệm mới: đọc [bắt đầu local/Kaggle](docs/training-start.md), kiểm bốn input, khóa phương án trước outer-test và làm theo README runner tương ứng. Runner hiện yêu cầu smoke thật cùng code/input/môi trường/CUDA trước full; quyền tự chủ CPU không có nghĩa được bỏ guard CUDA trong runner chưa hỗ trợ CPU full. Không ghi đè artifact đã nghiệm thu, sửa lock hồi tố hoặc normalize byte để né hash.

## Phân công và hướng tiếp theo

| Thành viên | Nhánh | Hiện trạng trên main |
|---|---|---|
| [Tùng](docs/tasks/dinhtung.md) | `dinhtung` | Đã nghiệm thu bốn đối chứng nghiên cứu từ PR #6; giữ nguyên các benchmark cũ và A3 triển khai. |
| [Đức](docs/tasks/vinhduc.md) | `vinhduc` | Nhiệm vụ mới: train SkateFormer, BlockGCN, DeGCN, JT-GraphFormer, DS-GCN; giữ bài contribution riêng; [báo cáo](docs/reports/vinhduc.md) |
| [Gia Bảo](docs/tasks/giabao.md) | `giabao` | Phát triển/tuning/demo, review và điều phối tích hợp; [báo cáo](docs/reports/giabao.md) |

Theo **GB-20261124-001**, cả hai triển khai và train theo [hướng dẫn mười model](docs/research/modern-model-benchmark.md): cùng input v2 `(N,8,32,33)`, recipe CE, nested LOSO, seed 42/142/242, fixed 0,5, F1 lớp Fall và mean/sample SD với A3. Mỗi người chạy A3 tham chiếu cùng môi trường; **không chờ duyệt từng bước** sau khi tự khóa M0/test/smoke PASS. Bảng chọn lọc của Tùng ở trên không phải kết quả chung của cả mười model.

Đức được thay backbone trong đợt mới, không bị giới hạn chỉ sửa A3. Nghiệm thu cũ và SkateFormer adapted small được giữ riêng. Hạn bài cũ **25/11/2026 (UTC+7)** không đổi; chưa chốt hạn riêng cho toàn bộ mười model, cần báo tiến độ/ETA/blocker tại mốc đó. Quyền train không đồng nghĩa đã chạy, đã nghiệm thu hoặc được thay dataset/deployment.

Tuning A3 theo [kế hoạch riêng](docs/research/a3-tuning-plan.md): đối chứng TCN/GRU, sáu recipe/model, cùng ngân sách 684 fits thiết kế, chọn bằng inner validation. Bộ lưu local PARTIAL chưa đủ weights/raw predictions/selection; chưa nghiệm thu kết quả tuning trên main và không tuyên bố vượt TCN/GRU. Các hướng pose thiếu/nhiễu, cùng mức báo động giả hoặc A3 gọn hơn trong [roadmap](docs/training-roadmap.md) vẫn là câu hỏi nghiên cứu, không phải lợi thế đã chứng minh.

AI/thành viên bắt đầu từ [AGENTS](AGENTS.md) → [bàn giao](docs/handoff.md) → [nhiệm vụ](docs/tasks/README.md) → [protocol](docs/research-protocol.md). Phát triển trên nhánh được giao; main giữ bản chuẩn đã review. Hỏi nhóm qua [Markdown](docs/discussions/README.md), đọc [quyết định hiện hành](docs/discussions/answers.md); không reset nhánh có bài làm hoặc giao lại việc đã được nhận.

## Cấu trúc và tài liệu

```text
demo_streamlit/               FallScope local, loader, player và test
training/backbone_benchmark/  TCN–A3, supplement GRU/CTR-GCN, skate SkateFormer
training/component_ablation/  Mã kiểm chứng thành phần và thời gian
results/backbone_benchmark/   Ba bộ bàn giao, checkpoint/lock/predictions
results/                     Kết quả thực nghiệm khác được giữ nguyên
data/gmdcsa24/                Bốn input chuẩn và manifest nguồn/hash
models/deployment/           Checkpoint/cấu hình triển khai cũ được bảo toàn
notebooks/                   01/02/03/06/07/08; history/ giữ 04/04b/05
docs/nhat-ky/                Mốc cập nhật cũ và bản lưu README
docs/reports/                Tiến độ/bằng chứng cá nhân
docs/discussions/            Hỏi-đáp và quyết định nhóm
scripts/                     Kiểm repo, kiểm/tải input và tạo biểu đồ
```

[Hướng dẫn notebook](docs/notebook-guide.md) · [Benchmark backbone](docs/research/backbone-benchmark.md) · [Thiết kế GRU/CTR-GCN](docs/research/gru-ctrgcn-addendum.md) · [Thiết kế SkateFormer](docs/research/skateformer-addendum.md) · [Đề cương](docs/de-cuong.pdf)

[Báo cáo Word](docs/bao-cao.docx) vẫn là một bản duy nhất, chưa bổ sung các benchmark backbone mới; không coi cập nhật README/demo là đã cập nhật Word. Các phiên bản Word trước nằm trong lịch sử Git.

## Giới hạn và cách cập nhật

Chỉ có bốn người và các outer fold đã được xem trong quá trình phát triển; lặp seed đo độ ổn định khi chạy lại, không chứng minh khả năng tổng quát. Chưa có tập xác nhận độc lập, chưa kiểm chứng như thiết bị y tế hoặc hệ thống cấp cứu. Demo dự đoán theo cửa sổ video, khác với đánh giá phân loại cả clip. [Kết quả trong các bài báo cùng bộ dữ liệu](docs/research/gmdcsa24-literature.md) chỉ dùng tham khảo vì khác giao thức.

Khi có kết quả đã kiểm chứng, **thay nội dung hiện trạng/bảng so sánh tương ứng trong README**, không chèn thêm khối “Cập nhật ngày…” lên đầu. Ghi phần thay đổi, trạng thái cũ, commit/PR/run, bằng chứng và giới hạn vào [nhật ký](docs/nhat-ky/README.md). Không xóa/ghi đè checkpoint hoặc kết quả gốc khi dọn tài liệu; không đưa log/weights chưa được nghiệm thu thành kết quả mới nhất.

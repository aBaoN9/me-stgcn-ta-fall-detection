# Phương pháp

MediaPipe trích 33 mốc trên một pose. Nhóm lưu mặt nạ phát hiện trực tiếp; nội suy vị trí tại đoạn thiếu nằm giữa hai mốc, dùng pose gần nhất ở biên, sau đó lấy 32 mốc đều trên toàn clip. Tâm hông `H = (P23 + P24)/2` và trung điểm vai `S = (P11 + P12)/2` lấy từ tọa độ 2D. Tọa độ khớp tương đối là `(P - H)/s`, trong đó `s` là trung vị độ dài `S - H` hợp lệ trên chuỗi. Dịch chuyển hông là `H(t) - H(0)`; góc thân chuẩn hóa dùng `atan2(Rx, -Ry)/π` với `R = S - H`. Xem [mã trích đặc trưng](../training/component_ablation/features.py).

- Motion-SVM dùng 49 thống kê từ bảy tín hiệu, với SVM nhân RBF và ngưỡng điểm quyết định `0`.
- Vanilla ST-GCN dùng tọa độ tương đối x/y và visibility, tổng hợp trung bình thời gian.
- ME-STGCN-TA thêm vận tốc x/y, góc thân và dịch chuyển hông x/y, tổng hợp bằng chú ý thời gian. Hai biến thể thêm cắt đoạn khi huấn luyện hoặc cắt đoạn kết hợp sai phân trung tâm. Không cắt thời gian hay vùng người khi suy luận. Các mạng dùng ngưỡng Softmax lớp ngã `0.5`; điểm chưa hiệu chuẩn.

## Đánh giá theo người

Với Nested LOSO, bốn lượt ngoài lần lượt giữ một nhóm chủ thể làm test. Trong phần còn lại, ba lượt xác thực theo chủ thể chọn thiết lập trước khi huấn luyện lại và dự đoán trên nhóm giữ ngoài. Cho mỗi seed, ghép nhãn/dự đoán kiểm tra ngoài của 160 clip để tính Accuracy, BA, độ nhạy và F1 ngã. ROC-AUC được tính riêng theo nhóm giữ ngoài, rồi lấy trung bình đều theo nhóm. Đọc [giao thức và bằng chứng](../results/final/README.md).

Kiến trúc là triển khai của nhóm dựa trên nguyên lý ST-GCN (Yan, Xiong và Lin, AAAI 2018; DOI `10.1609/aaai.v32i1.12328`). Mốc tư thế theo [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker). SVM nhân theo Cortes và Vapnik (1995; DOI `10.1007/BF00994018`); lựa chọn nhóm tín hiệu và cách ghép chúng là thiết kế của nhóm. Sai phân trung tâm dùng hai mốc lân cận và sai phân một phía ở hai đầu; xem Fornberg (1988; DOI `10.1090/S0025-5718-1988-0935077-0`). ROC-AUC theo Fawcett (2006; DOI `10.1016/j.patrec.2005.10.010`).

Các kết quả không xác nhận khả năng theo dõi nhiều người, độ trễ hay hiệu quả cảnh báo trên luồng camera liên tục.

# Nguồn và điều kiện sử dụng clip mẫu

Gói demo chỉ chứa các clip xử lý lại và thumbnail, không chứa bộ dữ liệu gốc.
Giấy phép áp dụng theo từng nhóm dưới đây; thumbnail giữ cùng giấy phép với clip.

| Tệp | Nguồn và tác giả | Giấy phép | Xử lý |
| --- | --- | --- | --- |
| `fall.*`, `adl.*`, `missing.*` | Ekram Alam, [GMDCSA-24 v2.1](https://doi.org/10.5281/zenodo.13354453) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Giảm kích thước, bỏ âm thanh, đổi sang 30 FPS; `missing` lấy 4 giây vùng nền của clip ADL |
| `cauca-*` | Jose Camilo Eraso, Elena Muñoz, Mariela Muñoz và Jesus Pinto, [CAUCAFall v5](https://doi.org/10.17632/7w7fccy7ky.5) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | AVI sang MP4/H.264, bỏ âm thanh |
| `urfd-*` | Bogdan Kwolek và Michal Kepski, [UR Fall Detection](https://fenix.ur.edu.pl/~mkepski/ds/uf.html) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | Chỉ giữ nửa phải RGB của video minh họa, mã hóa H.264, giữ số khung và FPS, không âm thanh; giữ giấy phép này khi chia sẻ bản dẫn xuất |
| `state-*` | Samruddhi Lakare, Shreeya Tapaswi, Vedant Karne và Yash Vidhate (2026), [Fall Detection Dataset (State-to-Fall + ADL)](https://github.com/samruddhi-2308/FallDetectionDataset/tree/2ea3acbb74db88a4c2d584b3b5a631f180b490f6) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) | Chuyển sang H.264, 25 FPS cố định, cạnh dài tối đa 960 px, bỏ âm thanh; không cắt thời lượng |

Tên và nhãn tệp gốc nằm trong `catalog.json`, `external_catalog.json` và
`community_sources.json`. Các clip State-to-Fall được chọn theo lớp và dung
lượng trước khi chạy dự đoán.

## State-to-Fall: thông báo đạo đức và quyền riêng tư

Giữ kèm [thông báo gốc](STATE_ETHICS.md) khi chia sẻ lại metadata hay chú thích
dẫn xuất. Clip thấy rõ mặt và cơ thể; chỉ dùng cho nghiên cứu hoặc giáo dục
hợp pháp và có đạo đức. Không tái định danh, lập hồ sơ, giám sát, phân biệt
đối xử hay gây hại cho người tham gia. Không dùng bộ dữ liệu làm tín hiệu
quyết định duy nhất trong hệ thống y tế hay an toàn khi chưa thẩm định phù hợp.

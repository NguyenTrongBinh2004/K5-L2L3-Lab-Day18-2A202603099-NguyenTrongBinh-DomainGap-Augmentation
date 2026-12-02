# Báo cáo Day 18

Mã số: 2A202603099
Link fork GitHub: https://github.com/NguyenTrongBinh2004/K5-L2L3-Lab-Day18-2A202603099-NguyenTrongBinh-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (Tesla T4 GPU)

## 1. Dữ liệu và rà nhãn

Kết quả rà nhãn từ lệnh `labels`: tập `test_real` (24 ảnh) có 102 `car` và 25 `person` (so với nhãn gán sẵn: giữ nguyên 126, chỉnh 0, thêm 1, xóa 17); tập `real_train` (30 ảnh) có 136 `car` và 12 `person` (giữ nguyên 145, chỉnh 1, thêm 2, xóa 31). Lỗi phổ biến nhất của bộ gán sẵn YOLO26x là gán nhầm người đang điều khiển xe máy hoặc xe đạp thành `person` (chiếm phần lớn trong 48 box bị xóa ở hai tập), bên cạnh việc gán thừa các vật thể ở quá xa dưới ngưỡng 12×12 pixel và bỏ sót một số vật thể bị che khuất một phần như trong ảnh `r015.jpg` và `r028.jpg`. Trường hợp khó quyết định nhất khi rà là các cụm người và phương tiện chồng lấn ở rìa khung hình hoặc kích thước xấp xỉ 12×12 pixel như ở ảnh `r020.jpg` và `r069.jpg`, cần phóng to để xác định rõ người đi bộ độc lập với người đi xe trước khi giữ hoặc xóa box.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 65.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 42.1 | 64.5 | 19.7 | 86.8 |
| synth_only | 30.4 | 40.6 | 20.1 | 95.5 |

Mô hình `synth_only` đạt 95.5 AP50 trên ảnh mô phỏng nhưng giảm mạnh xuống 30.4 AP50 trên ảnh thật (chênh lệch 65.1 điểm AP50, Recall chỉ đạt 26.0%). Quan sát ảnh `results/synth_only_misses.jpg`, tại khung hình `[điền tên ảnh có khung đỏ, ví dụ r024.jpg hoặc r026.jpg]`, mô hình bỏ sót `[mô tả vật bị khung đỏ: người đi bộ kích thước nhỏ / ô tô bị che khuất một phần]`. Nguyên nhân chính do sự khác biệt miền dữ liệu giữa đồ họa CARLA và cảnh đường phố thực tế: ảnh mô phỏng có bề mặt vật liệu đồng nhất, đường biên sắc nét và ánh sáng chuẩn, trong khi ảnh thật có bóng đổ phức tạp, độ tương phản thấp, nhiễu cảm biến và các vật thể bị che khuất khiến đặc trưng học từ simulator khó tổng quát hóa.

## 3. Quá trình thử nghiệm

Quá trình thử nghiệm được thực hiện tuần tự bằng cách thay đổi từng yếu tố trên cùng 30 ảnh thật và tập kiểm thử 24 ảnh thật (không lọc loại ảnh mô phỏng, lấy ngẫu nhiên từ 448 ảnh CARLA theo seed 0):
- **Lượt `thu1` (30 thật + 200 synth, không augment):** Giả thuyết việc bổ sung 200 ảnh mô phỏng sẽ bù đắp tình trạng thiếu mẫu của 30 ảnh thật. Kết quả AP50 thật tăng vọt từ 42.1 lên 52.4 (`car` tăng từ 64.5 lên 71.7, `person` tăng từ 19.7 lên 33.0, Precision đạt 81.7), nên quyết định giữ hướng trộn dữ liệu mô phỏng và thử điều chỉnh tỷ lệ ở lượt sau.
- **Lượt `thu2` (30 thật + 100 synth, không augment):** Giả thuyết giảm lượng ảnh mô phỏng xuống 100 sẽ hạn chế nhiễu domain gap và giữ tỷ trọng ảnh thật cao hơn. Kết quả đạt 51.8 AP50 (`car` giảm nhẹ còn 68.8 nhưng `person` tăng lên 34.8, Recall đạt 54.3), cho thấy 100 ảnh synth đủ giúp nhận diện người đi bộ tốt mà vẫn tiết kiệm thời gian huấn luyện, nên giữ mức 100 synth làm nền cho các lượt augmentation.
- **Lượt `thu3` (30 thật + 100 synth + `augment.fliplr: 0.5`):** Giả thuyết lật ngang ngẫu nhiên giúp tăng đa dạng hướng di chuyển của xe và người. Kết quả đạt 51.6 AP50; dù `car` giảm nhẹ xuống 65.5 nhưng `person` tăng lên mức cao nhất là 37.7 và Recall đạt 55.9, nên tiếp tục giữ `fliplr: 0.5` và bổ sung kỹ thuật thu hẹp khoảng cách miền dữ liệu.
- **Lượt `thu4` (30 thật + 100 synth + `fliplr: 0.5` + `offline`: `copies: 1`, `style: "fda"`, `apply_to: "synth"`, `paste_person: 3`, `paste_car: 2`):** Giả thuyết chuyển đổi phổ màu FDA từ ảnh train thật sang ảnh mô phỏng kết hợp dán thêm vật thể nhỏ sẽ giảm domain gap và tăng khả
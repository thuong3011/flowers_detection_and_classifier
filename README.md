# 🌸 Flower Detection and Classification

Hệ thống **phát hiện và phân loại hoa bằng Computer Vision**, kết hợp mô hình Object Detection và Fine-Grained Image Classification theo kiến trúc hai giai đoạn. Hệ thống không chỉ xác định vị trí từng bông hoa trong ảnh mà còn nhận diện loài hoa thuộc **102 lớp** trong bộ dữ liệu Oxford 102 Flowers. Dự án cung cấp **web demo sử dụng Flask API** để người dùng tải ảnh lên và xem kết quả phát hiện, phân loại trực tiếp trên giao diện.
<img width="1321" height="706" alt="demo" src="https://github.com/user-attachments/assets/6e7b4f36-e916-4ca2-af7a-0df08741278b" />

## ✨ Chức năng chính

- Phát hiện và khoanh vùng nhiều bông hoa trong cùng một ảnh.
- Phân loại chi tiết 102 loài hoa thuộc Oxford 102 Flowers.
- Xử lý các ảnh có bó hoa, nền phức tạp và một phần hoa bị che khuất.
- Sử dụng kỹ thuật cắt ảnh vuông `crop_square_real` để chuẩn hóa vùng ảnh đầu vào cho bộ phân loại.
- Áp dụng **4-View Test-Time Augmentation (TTA)** nhằm tăng tính ổn định khi suy luận.
- Từ chối dự đoán có độ tin cậy thấp hoặc không đủ khác biệt giữa hai lớp đứng đầu bằng cơ chế OOD Rejection.
- Cung cấp giao diện web demo; Flask API tiếp nhận ảnh từ giao diện, gọi pipeline AI và gửi kết quả trở lại để hiển thị.

## 🏗️ Kiến trúc hệ thống

```mermaid
flowchart TD
    A[Người dùng chọn ảnh] --> B[Giao diện web demo]
    B --> C[Flask API]
    C --> D[YOLOv8l-OIV7<br/>Phát hiện hoa]
    D --> E[Bounding Boxes]
    E --> F[Cắt và chuẩn hóa vùng hoa<br/>crop_square_real]
    F --> G[ConvNeXt-Tiny<br/>Phân loại 102 loài hoa]
    G --> H[4-View TTA]
    H --> I[OOD Rejection]
    I --> J{Dự đoán đạt điều kiện?}
    J -->|Có| K[Nhãn loài hoa và độ tin cậy]
    J -->|Không| L[Unknown]
    K --> M[Flask API trả kết quả]
    L --> M
    M --> N[Hiển thị kết quả trên giao diện]
```

### Giai đoạn 1 – Object Detection

- **Mô hình:** YOLOv8l-OIV7, sử dụng mô hình tiền huấn luyện trên OpenImages V7.
- **Nhiệm vụ:** xác định vị trí từng bông hoa và tạo Bounding Box.
- **Dữ liệu:** 8.058 đối tượng hoa có gán nhãn, bao gồm dữ liệu từ Roboflow, ảnh bó hoa bổ sung và các ảnh nền khó (*Hard Negatives*).
- **Mục tiêu xử lý:** giúp mô hình tập trung vào bông hoa, hạn chế nhầm lẫn với giấy gói, lá cây, tường và các chi tiết nền.

### Giai đoạn 2 – Fine-Grained Classification

- **Mô hình:** ConvNeXt-Tiny, được tinh chỉnh (*fine-tune*) trên bộ dữ liệu Oxford 102 Flowers.
- **Nhiệm vụ:** phân loại vùng ảnh hoa thành một trong 102 loài.
- **Dữ liệu:** 8.189 ảnh thuộc 102 lớp hoa.
- **Tiền xử lý:** sử dụng `crop_square_real` để tạo vùng ảnh vuông phù hợp với đầu vào mô hình.
- **Tăng cường khi suy luận:** sử dụng 4-View TTA để tổng hợp kết quả từ nhiều góc nhìn.

### Bộ lọc hậu xử lý – OOD Rejection

Không phải ảnh đầu vào nào cũng thuộc 102 lớp hoa mà mô hình đã học. Vì vậy, hệ thống sử dụng cơ chế OOD Rejection dựa trên:

- Ngưỡng độ tin cậy của dự đoán Top-1.
- Tỷ lệ chênh lệch giữa xác suất Top-1 và Top-2.

Khi dự đoán không đáp ứng điều kiện, hệ thống trả về `Unknown`. Cách làm này giúp hạn chế việc gán nhầm một loài hoa trong danh sách cho ảnh nằm ngoài phạm vi dữ liệu huấn luyện.


### Kết quả Object Detection – YOLOv8l-OIV7

Mô hình được huấn luyện tổng cộng **63 epochs**; quá trình huấn luyện được tiếp tục bằng cơ chế `--resume` từ epoch 27. Theo kết quả được ghi nhận trong dự án:

| Chỉ số | Kết quả |
|---|---:|
| mAP@0.5 cao nhất | **0.8595** – tại epoch 50 |
| Precision cao nhất | **0.8540** – tại epoch 41 |

Bộ chỉ số đánh giá được báo cáo riêng:

| Chỉ số | Giá trị |
|---|---:|
| mAP@0.5 | 0.8440 |
| mAP@0.5:0.95 | 0.5415 |
| Precision | 0.8118 |
| Recall | 0.7997 |


### Kết quả Fine-Grained Classification – ConvNeXt-Tiny

- Độ chính xác trên tập Validation: **trên 99%** trên bộ dữ liệu.





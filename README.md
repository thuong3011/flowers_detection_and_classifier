### 🏗️ Giới thiệu về Baseline của hệ thống

Trong dự án này, kết hợp giữa mô hình Phát hiện đối tượng và mô hình Phân loại ảnh chi tiết. Thay vì sử dụng một mô hình End-to-End phức tạp, nhóm lựa chọn tách biệt hai bài toán để tối ưu hóa khả năng trích xuất đặc trưng và xử lý các bối cảnh ảnh thực tế phức tạp (bó hoa, bị che khuất, nền nhiễu).
<img width="605" height="634" alt="image" src="https://github.com/user-attachments/assets/40379504-28e6-456d-b776-cc48a3283715" />

#### 1.Baseline
Hệ thống Baseline thực hiện 3 chức năng chính:

*   **Giai đoạn 1 - Object Detection:**
    *   Sử dụng mô hình **YOLOv8l-OIV7** (tiền huấn luyện trên OpenImages V7).
    *   **Chức năng:** Khoanh vùng (Bounding Box) chính xác từng bông hoa trong ảnh, kể cả trong các bó hoa phức tạp. Mô hình được huấn luyện để phân biệt hoa với các yếu tố gây nhiễu (giấy gói, lá, nền tường) nhờ tập dữ liệu chứa ảnh nền khó (Hard Negatives).
*   **Giai đoạn 2 - Fine-Grained Classification:**
    *   Sử dụng mô hình **ConvNeXt-Tiny** được tinh chỉnh trên bộ dữ liệu Oxford 102 Flowers.
    *   **Chức năng:** Phân loại chính xác 102 loài hoa có hình thái tương đồng cao. Kết hợp kỹ thuật cắt ảnh vuông (`crop_square_real`) và Suy luận tăng cường đa góc nhìn (`4-View TTA`) để ổn định kết quả.
*   **Bộ lọc Hậu xử lý (OOD Rejection):**
    *   **Chức năng:** Từ chối các mẫu nằm ngoài phân phối (Out-of-Distribution). Dựa trên ngưỡng độ tin cậy và tỷ lệ biên độ Top-1/Top-2, hệ thống sẽ chủ động gắn nhãn **"Unknown"** cho các loài hoa không nằm trong danh mục 102 loài (ví dụ: hoa ly hồng), tránh việc mô hình đoán bừa với độ tin cậy giả.

**Quy mô dữ liệu huấn luyện:**
*   **Giai đoạn 1:** **8.058** đối tượng hoa có gán nhãn (bao gồm dữ liệu từ Roboflow, bó hoa bổ sung và ảnh nền khó).
*   **Giai đoạn 2:** **8.189** ảnh thuộc **102** loài hoa (bộ dữ liệu chuẩn Oxford 102 Flowers).

**Chỉ số hiệu năng Giai đoạn 1 (YOLOv8l-OIV7):**
*   *Quá trình huấn luyện:* 63 epochs (sử dụng cơ chế `--resume` tại epoch 27), không ghi nhận hiện tượng Overfitting.
*   *Đỉnh mAP@0.5:* **0.8595** (tại Epoch 50).
*   *Đỉnh Precision:* **0.8540** (tại Epoch 41).
    *   **mAP@0.5:** 0.8440
    *   **mAP@0.5:0.95:** 0.5415
    *   **Recall:** 0.7997
    *   **Precision:** 0.8118

**Chỉ số hiệu năng Giai đoạn 2 (ConvNeXt-Tiny):**
*   *Độ chính xác trên tập Validation (Validation Accuracy):* **> 99%** trên bộ dữ liệu Oxford 102 Flowers.

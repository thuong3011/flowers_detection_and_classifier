# Flower Detection and 102-Species Classification

Dự án thị giác máy tính hai giai đoạn để phát hiện và phân loại hoa:

1. **YOLOv8** phát hiện vùng chứa hoa trong ảnh.
2. **ConvNeXt-Tiny** phân loại vùng hoa thành một trong 102 loài Oxford Flowers 102.

Pipeline đã hỗ trợ cắt ảnh kèm nới biên, vẽ bounding box, hiển thị tên loài, độ tin cậy và Top-3 kết quả.

## Tính năng

- Phát hiện vị trí hoa bằng mô hình YOLO.
- Phân loại 102 loài hoa bằng ConvNeXt-Tiny.
- Huấn luyện theo hai giai đoạn: freeze backbone rồi fine-tune toàn mô hình.
- Early stopping, AMP trên GPU CUDA, Cosine Annealing và Top-1/Top-5 Accuracy.
- Đánh giá bằng Accuracy và Macro F1-Score.
- Hỗ trợ ảnh có tên file chứa ký tự tiếng Việt.
- Gộp nhiều bộ dữ liệu YOLO, tự chuyển polygon thành bounding box và thêm ảnh nền âm tính.

## Cấu trúc thư mục

```text
.
├── flower102_classifier/
│   ├── config.py          # Cấu hình mô hình, dữ liệu và huấn luyện
│   ├── dataset.py         # Tạo DataLoader và ánh xạ tên loài
│   ├── model.py           # ConvNeXt-Tiny và EfficientNet-V2-S
│   ├── train.py           # Huấn luyện hai giai đoạn
│   ├── evaluate.py        # Đánh giá mô hình phân loại
│   ├── predict.py         # Dự đoán một ảnh
│   └── requirements.txt
└── flower_detector/
    ├── data/              # Dữ liệu YOLO gốc
    ├── merge_dataset.py   # Gộp và chuẩn hóa dữ liệu YOLO
    ├── train_detector.py  # Huấn luyện YOLO detector
    └── detect_and_classify.py
```

## Chuẩn bị dữ liệu

### 1. Dữ liệu phân loại 102 loài

Đặt dữ liệu trong `flower102_classifier/data/` theo cấu trúc sau:

```text
flower102_classifier/
└── data/
    ├── cat_to_name.json
    ├── train/
    │   ├── 1/
    │   ├── 2/
    │   └── ...
    ├── valid/
    │   ├── 1/
    │   ├── 2/
    │   └── ...
    └── test/
        ├── 1/
        ├── 2/
        └── ...
```

Mỗi thư mục số là một lớp. File `cat_to_name.json` ánh xạ mã thư mục sang tên loài, ví dụ:

```json
{
  "1": "pink primrose",
  "2": "hard-leaved pocket orchid"
}
```

Có thể thay đổi thư mục dữ liệu và checkpoint bằng biến môi trường:

```bash
# Windows
set FLOWER_DATA_DIR=data
set FLOWER_CKPT_DIR=checkpoints
set FLOWER_NUM_WORKERS=2

# Linux/macOS
export FLOWER_DATA_DIR=data
export FLOWER_CKPT_DIR=checkpoints
export FLOWER_NUM_WORKERS=2
```

### 2. Dữ liệu phát hiện YOLO

Đặt dữ liệu ở `flower_detector/data/` theo chuẩn YOLO:

```text
flower_detector/
└── data/
    ├── data.yaml
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── valid/
    │   ├── images/
    │   └── labels/
    └── test/
        ├── images/
        └── labels/
```

Mỗi file nhãn dùng định dạng YOLO; lớp hoa duy nhất có `class_id = 0`.

## Huấn luyện mô hình phân loại

Chạy từ thư mục gốc:

```bash
cd flower102_classifier
python train.py
```

Mô hình mặc định:

- Kiến trúc: `convnext_tiny`
- Kích thước ảnh: `224 x 224`
- Batch size: `32`
- Stage 1: đóng backbone, huấn luyện 5 epoch
- Stage 2: fine-tune 30 epoch
- Checkpoint tốt nhất: `flower102_classifier/checkpoints/best_model.pth`

Đánh giá checkpoint:

```bash
python evaluate.py
```

Dự đoán một ảnh:

```bash
python predict.py --image duong_dan/anh.jpg --ckpt checkpoints/best_model.pth --topk 5
```

## Huấn luyện YOLO detector

Từ thư mục gốc:

```bash
cd flower_detector
python train_detector.py --data-dir data --weights yolov8s.pt --epochs 80 --imgsz 640 --batch 16
```

Một số tùy chọn hữu ích:

```bash
python train_detector.py --help
python train_detector.py --resume
python train_detector.py --resume checkpoints/last.pt
```

Checkpoint mặc định được lưu tại:

- `flower_detector/checkpoints/best_yolo.pt`
- `flower_detector/checkpoints/last.pt`

Các tùy chọn môi trường:

```bash
set YOLO_DATA_DIR=data
set YOLO_PROJECT_DIR=runs
set YOLO_SAVE_BEST=checkpoints/best_yolo.pt
set YOLO_SAVE_LAST=checkpoints/last.pt
set YOLO_NUM_WORKERS=2
```

## Gộp dữ liệu detector

Script `merge_dataset.py` gộp:

- Bộ dữ liệu gốc trong `flower_detector/data/`
- Bộ bó hoa trong `flower_detector/extra_data/bouquets_raw/`
- Ảnh nền trong `flower_detector/extra_data/negatives_raw/`

Chạy:

```bash
cd flower_detector
python merge_dataset.py
```

Kết quả được tạo tại `flower_detector/data_merged/`. Chương trình tự chuyển polygon sang YOLO bounding box, loại ảnh hỏng và tạo `data.yaml` với một lớp `flower`.

## Chạy pipeline hoàn chỉnh

Sau khi có checkpoint của cả hai mô hình:

```bash
python flower_detector/detect_and_classify.py ^
  --image duong_dan/anh.jpg ^
  --yolo-ckpt flower_detector/checkpoints/best_yolo.pt ^
  --cls-ckpt flower102_classifier/checkpoints/best_model.pth ^
  --det-conf 0.35 ^
  --det-iou 0.50 ^
  --cls-conf 0.45 ^
  --save-out flower_detector/result_output.jpg
```

Pipeline sẽ:

- Phát hiện mọi vùng có khả năng chứa hoa.
- Cắt vùng phát hiện và chuẩn hóa thành ảnh vuông.
- Phân loại bằng ConvNeXt-Tiny.
- Đánh dấu kết quả trên ảnh đầu ra.
- Hiển thị Top-3 loài có xác suất cao nhất.

Nếu xác suất phân loại thấp hơn `--cls-conf`, nhãn đầu ra được đánh dấu là `Unknown`.

## Các checkpoint và dữ liệu

Thư mục dữ liệu, ảnh và checkpoint thường không được upload lên GitHub vì đã được khai báo trong `.gitignore`, bao gồm:

- `flower102_classifier/data/`
- `flower102_classifier/checkpoints/`
- `flower_detector/data/`
- `flower_detector/checkpoints/`
- `flower_detector/runs/`
- `extra_data/`
- `data_merged/`
- Các file `.jpg`, `.png`, `.pth`, `.pt`

Khi clone dự án, cần tải hoặc chuẩn bị lại dữ liệu và checkpoint bằng chính quy trình ở trên.

## Công nghệ sử dụng

- PyTorch / torchvision
- ConvNeXt-Tiny
- Ultralytics YOLOv8
- OpenCV
- Pillow
- NumPy
- scikit-learn
- PyYAML
- tqdm

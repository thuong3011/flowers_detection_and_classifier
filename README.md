# Flower Detection and 102-Species Classification

Dự án thị giác máy tính hai giai đoạn để phát hiện và phân loại hoa:

1. **YOLOv8** phát hiện vùng chứa hoa trong ảnh.
2. **ConvNeXt-Tiny** phân loại vùng hoa thành một trong 102 loài Oxford Flowers 102.


## Tính năng

- Phát hiện vị trí hoa bằng mô hình YOLO.
- Phân loại 102 loài hoa bằng ConvNeXt-Tiny.
- Huấn luyện theo hai giai đoạn: freeze backbone rồi fine-tune toàn mô hình.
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




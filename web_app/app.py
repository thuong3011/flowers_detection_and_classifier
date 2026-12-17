import sys
import time
import uuid
import webbrowser
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError


ROOT_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = WEB_DIR / "static" / "uploads"
RESULT_DIR = WEB_DIR / "static" / "results"
YOLO_CHECKPOINT = ROOT_DIR / "flower_detector" / "model" / "best_yolo.pt"
CLS_CHECKPOINT = ROOT_DIR / "flower102_classifier" / "model" / "best_model.pth"

sys.path.insert(0, str(ROOT_DIR / "flower_detector"))
sys.path.insert(0, str(ROOT_DIR / "flower102_classifier"))

from detect_and_classify import TwoStageFlowerPipeline, draw_predictions  # noqa: E402
from flower_names_vi import to_vietnamese_name  # noqa: E402


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {
    "jpg", "jpeg", "jfif", "png", "webp", "bmp", "dib",
    "gif", "tif", "tiff", "ico", "avif",
}
pipeline = None


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def read_image(path: Path) -> np.ndarray:
    """Decode common still and animated image formats to a BGR array."""
    with Image.open(path) as image:
        image.seek(0)
        rgb_image = ImageOps.exif_transpose(image).convert("RGB")
        return cv2.cvtColor(np.asarray(rgb_image), cv2.COLOR_RGB2BGR)


def get_pipeline() -> TwoStageFlowerPipeline:
    global pipeline
    if pipeline is None:
        pipeline = TwoStageFlowerPipeline(
            yolo_ckpt=str(YOLO_CHECKPOINT),
            cls_ckpt=str(CLS_CHECKPOINT),
        )
    return pipeline


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Vui lòng chọn một ảnh."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Vui lòng chọn một ảnh."}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Loại ảnh không được hỗ trợ"}), 400

    token = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    extension = file.filename.rsplit(".", 1)[1].lower()
    original_name = f"{token}.{extension}"
    original_path = UPLOAD_DIR / original_name
    file.save(original_path)

    try:
        image_bgr = read_image(original_path)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return jsonify({"error": "Không thể đọc nội dung ảnh."}), 400

    try:
        det_conf = float(request.form.get("det_conf", 0.35))
        cls_conf = float(request.form.get("cls_conf", 0.45))
    except ValueError:
        return jsonify({"error": "Ngưỡng phát hiện không hợp lệ."}), 400

    det_conf = min(max(det_conf, 0.05), 0.95)
    cls_conf = min(max(cls_conf, 0.05), 0.95)

    started = time.perf_counter()
    predictions = get_pipeline().predict(
        image_bgr,
        det_conf=det_conf,
        det_iou=0.50,
        cls_conf=cls_conf,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000

    annotated = draw_predictions(image_bgr, predictions)
    result_name = f"{token}_result.jpg"
    result_path = RESULT_DIR / result_name
    cv2.imwrite(str(result_path), annotated)

    results = []
    height, width = image_bgr.shape[:2]
    for index, item in enumerate(predictions, start=1):
        x1, y1, x2, y2 = item["box"]
        english_name = item["label"].replace("Unknown (", "").replace("?)", "")
        vietnamese_name = to_vietnamese_name(english_name)
        if item["label"].startswith("Unknown"):
            status = "unknown"
            vietnamese_name = "Không xác định"
        else:
            status = "recognized"

        top3 = [
            {
                "english": name,
                "vietnamese": to_vietnamese_name(name),
                "confidence": round(prob * 100, 2),
            }
            for name, prob in item["top3"]
        ]

        results.append({
            "id": index,
            "name": vietnamese_name,
            "english": english_name,
            "confidence": round(item["cls_conf"] * 100, 2),
            "det_confidence": round(item["det_conf"] * 100, 2),
            "status": status,
            "box": [x1, y1, x2, y2],
            "box_percent": [
                round(x1 / width * 100, 2),
                round(y1 / height * 100, 2),
                round((x2 - x1) / width * 100, 2),
                round((y2 - y1) / height * 100, 2),
            ],
            "top3": top3,
        })


@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "detector": YOLO_CHECKPOINT.exists(),
        "classifier": CLS_CHECKPOINT.exists(),
    })


if __name__ == "__main__":
    url = "http://127.0.0.1:5000"
    print(f"FlowerLens đang chạy tại {url}")
    from threading import Timer

    Timer(1, webbrowser.open, args=(url,)).start()
    app.run(host="127.0.0.1", port=5000, debug=False)

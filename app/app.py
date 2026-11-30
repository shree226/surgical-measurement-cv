"""Flask app: live webcam stream with YOLO detections."""
import sys
from pathlib import Path

import cv2
from flask import Flask, Response, render_template
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from surgical_cv.config import BEST_WEIGHTS, IMG_SIZE  # noqa: E402

app = Flask(__name__)

if not BEST_WEIGHTS.exists():
    raise FileNotFoundError(f"Model file not found at {BEST_WEIGHTS}")
model = YOLO(str(BEST_WEIGHTS))

cap = cv2.VideoCapture(0)


def generate_frames():
    while True:
        success, frame = cap.read()
        if not success:
            break

        annotated_frame = model(frame, imgsz=IMG_SIZE, verbose=False)[0].plot()
        ret, buffer = cv2.imencode(".jpg", annotated_frame)
        if not ret:
            continue

        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video")
def video():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

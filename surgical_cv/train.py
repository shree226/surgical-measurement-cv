"""Step 4: train YOLOv8 on the prepared dataset and export to TorchScript."""
from ultralytics import YOLO

from surgical_cv.config import BASE_WEIGHTS, DATASET_YAML, IMG_SIZE, RUNS_DIR


def main():
    model = YOLO(BASE_WEIGHTS)

    model.train(
        data=str(DATASET_YAML),
        project=str(RUNS_DIR),
        epochs=50,
        batch=8,
        imgsz=IMG_SIZE,
        device="cpu",
        workers=2,
        amp=False,
        plots=False,
        cache=False,
    )

    # Writes the .torchscript file next to the trained weights in runs/.
    # Copy runs/.../weights/best.pt to models/best.pt to use it in the app.
    model.export(format="torchscript")


if __name__ == "__main__":
    main()

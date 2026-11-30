"""Central path and parameter configuration.

All paths are resolved relative to the project root, so the pipeline works
from any machine / checkout location.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_IMAGE = DATA_DIR / "raw" / "tools.jpg"
RAW_LABELS = RAW_IMAGE.with_suffix(".txt")  # YOLO labels for the source image
AUGMENTED_DIR = DATA_DIR / "augmented"
DATASET_DIR = DATA_DIR / "dataset"
DATASET_YAML = DATASET_DIR / "dataset.yaml"

MODELS_DIR = ROOT / "models"
BEST_WEIGHTS = MODELS_DIR / "best.pt"
BASE_WEIGHTS = "yolov8n.pt"  # downloaded automatically by ultralytics
RUNS_DIR = ROOT / "runs"

IMG_SIZE = 256  # training size; inference must use the same size
NUM_AUGMENTED = 400
TRAIN_SPLIT = 0.8
CLASS_NAMES = ["reamer", "guide_wire", "instrument"]

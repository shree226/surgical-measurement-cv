"""Step 1: write the YOLO label file for the source image.

The boxes below are hand-annotated pixel coordinates for data/raw/tools.jpg
(1200x1600). If you re-annotate with a tool such as CVAT, Label Studio or
Roboflow, just export YOLO format to data/raw/tools.txt and skip this step.

    python -m surgical_cv.label            # write data/raw/tools.txt
    python -m surgical_cv.label --preview  # also save a preview with boxes drawn
"""
import argparse

from PIL import Image

from surgical_cv.boxes import draw_boxes, read_labels, write_labels, xyxy_to_yolo
from surgical_cv.config import CLASS_NAMES, RAW_IMAGE, RAW_LABELS

REAMER, GUIDE_WIRE, INSTRUMENT = (CLASS_NAMES.index(n) for n in ("reamer", "guide_wire", "instrument"))

# (class_id, x_min, y_min, x_max, y_max) in pixels of the source image
SOURCE_BOXES = [
    # gold instruments (top of tray)
    (INSTRUMENT, 470, 160, 760, 290),   # drill guide block
    (INSTRUMENT, 375, 280, 700, 345),   # threaded rod with knob
    (INSTRUMENT, 452, 355, 690, 685),   # angled gauge (40-65 scale)
    # reamers / drill bits (bottom of tray, left to right)
    (REAMER, 283, 818, 350, 1500),
    (REAMER, 375, 800, 432, 1445),
    (REAMER, 450, 790, 500, 1438),
    (REAMER, 490, 805, 540, 1428),
    (REAMER, 535, 815, 580, 1455),
    (REAMER, 620, 828, 657, 1458),
    (REAMER, 665, 858, 697, 1405),
    (REAMER, 705, 820, 737, 1440),
    # bundle of guide wires (left side, overlapping, labelled as one group)
    (GUIDE_WIRE, 210, 95, 335, 1198),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preview", action="store_true", help="save data/raw/tools_preview.jpg")
    args = parser.parse_args()

    width, height = Image.open(RAW_IMAGE).size
    write_labels(RAW_LABELS, xyxy_to_yolo(SOURCE_BOXES, width, height))
    print(f"Wrote {len(SOURCE_BOXES)} boxes to {RAW_LABELS}")

    if args.preview:
        out = RAW_IMAGE.with_name(RAW_IMAGE.stem + "_preview.jpg")
        draw_boxes(Image.open(RAW_IMAGE), read_labels(RAW_LABELS)).save(out)
        print(f"Preview saved to {out}")


if __name__ == "__main__":
    main()

"""YOLO label helpers: read/write label files, convert formats, draw previews.

A YOLO label is (class_id, x_center, y_center, width, height), normalised to 0-1.
A pixel box is (class_id, x_min, y_min, x_max, y_max).
"""
from PIL import ImageDraw

from surgical_cv.config import CLASS_NAMES


def read_labels(path):
    labels = []
    for line in path.read_text().splitlines():
        if line.strip():
            c, *xywh = line.split()
            labels.append((int(c), *map(float, xywh)))
    return labels


def write_labels(path, labels):
    path.write_text("".join(
        f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in labels
    ))


def yolo_to_xyxy(labels, width, height):
    return [
        (c, (x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height)
        for c, x, y, w, h in labels
    ]


def xyxy_to_yolo(boxes, width, height):
    return [
        (c, (x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height)
        for c, x1, y1, x2, y2 in boxes
    ]


def draw_boxes(image, labels):
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    colors = ["red", "cyan", "magenta", "yellow", "lime"]
    for c, x1, y1, x2, y2 in yolo_to_xyxy(labels, *image.size):
        color = colors[c % len(colors)]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
        draw.text((x1 + 4, y1 + 4), CLASS_NAMES[c], fill=color)
    return image

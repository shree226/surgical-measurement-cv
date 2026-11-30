"""Step 2: generate augmented image + label pairs from the labelled source image.

Each sample goes through:
  1. copy-paste   - extra copies of labelled tools pasted onto free areas
  2. geometry     - 90-degree turns, mirroring, small rotation, zoom/shift,
                    perspective tilt; boxes are transformed with the image
  3. photometric  - hue/saturation/brightness, contrast, blur, noise, JPEG quality

    python -m surgical_cv.augment                       # NUM_AUGMENTED images
    python -m surgical_cv.augment --count 50 --seed 1   # custom count / seed
    python -m surgical_cv.augment --preview             # also save data/augmented_preview.jpg
"""
import argparse
import shutil

import cv2
import numpy as np
from PIL import Image

from surgical_cv.boxes import draw_boxes, read_labels, write_labels, xyxy_to_yolo, yolo_to_xyxy
from surgical_cv.config import AUGMENTED_DIR, DATA_DIR, NUM_AUGMENTED, RAW_IMAGE, RAW_LABELS

# Tunable augmentation parameters
AUG = dict(
    max_pastes=4,          # copy-paste: up to this many extra tools per image
    rot90=True,            # random 0/90/180/270 turn
    fliplr=0.5,            # probability of mirroring
    degrees=10,            # small rotation, +/- degrees (keep small: boxes grow when rotated)
    scale=(0.7, 1.2),      # zoom range
    translate=0.1,         # shift, fraction of image size
    perspective=0.04,      # corner jitter, fraction of image size
    min_visible=0.4,       # drop boxes with less than this fraction left inside the image
    hue=8,                 # +/- hue shift (OpenCV hue range is 0-179)
    saturation=(0.6, 1.4),
    brightness=(0.6, 1.4),
    contrast=(0.7, 1.3),
    blur_p=0.25,
    noise_p=0.25,
    jpeg_quality=(60, 95),
)
FILL = (114, 114, 114)  # border colour for areas outside the warped image


# ---------------------------------------------------------------- copy-paste

def _overlaps(a, b, margin=5):
    return not (a[2] + margin <= b[0] or b[2] + margin <= a[0] or
                a[3] + margin <= b[1] or b[3] + margin <= a[1])


def _feather(h, w, width=6):
    """Alpha mask that fades out at the edges, so pasted crops have no hard seam."""
    dy = np.minimum(np.arange(h), np.arange(h)[::-1])
    dx = np.minimum(np.arange(w), np.arange(w)[::-1])
    return np.clip((np.minimum.outer(dy, dx) + 1) / width, 0, 1)[..., None]


def copy_paste(image, boxes, rng):
    """Paste copies of labelled tools (randomly turned/mirrored) where they overlap nothing."""
    h, w = image.shape[:2]
    out, boxes = image.copy(), list(boxes)
    sources = [(c, *map(int, xyxy)) for c, *xyxy in boxes]

    for _ in range(rng.integers(0, AUG["max_pastes"] + 1)):
        c, x1, y1, x2, y2 = sources[rng.integers(len(sources))]
        crop = np.rot90(image[y1:y2, x1:x2], rng.integers(4))
        if rng.random() < 0.5:
            crop = crop[:, ::-1]
        crop = np.ascontiguousarray(crop)
        ch, cw = crop.shape[:2]
        if cw >= w or ch >= h:
            continue

        for _ in range(30):
            px, py = int(rng.integers(0, w - cw)), int(rng.integers(0, h - ch))
            cand = (px, py, px + cw, py + ch)
            if not any(_overlaps(cand, b[1:]) for b in boxes):
                break
        else:
            continue  # no free spot found

        alpha = _feather(ch, cw)
        region = out[py:py + ch, px:px + cw].astype(np.float32)
        out[py:py + ch, px:px + cw] = (alpha * crop + (1 - alpha) * region).astype(np.uint8)
        boxes.append((c, *cand))

    return out, boxes


# ---------------------------------------------------------------- geometry

def random_transform(w, h, rng):
    """Build one 3x3 homography combining all geometric augmentations."""
    M = np.eye(3)

    if AUG["rot90"]:
        for _ in range(rng.integers(4)):  # 90 degrees counter-clockwise, swaps width/height
            M = np.array([[0, 1, 0], [-1, 0, w], [0, 0, 1]]) @ M
            w, h = h, w

    if rng.random() < AUG["fliplr"]:
        M = np.array([[-1, 0, w], [0, 1, 0], [0, 0, 1]]) @ M

    A = np.eye(3)
    A[:2] = cv2.getRotationMatrix2D((w / 2, h / 2),
                                    rng.uniform(-AUG["degrees"], AUG["degrees"]),
                                    rng.uniform(*AUG["scale"]))
    A[0, 2] += rng.uniform(-AUG["translate"], AUG["translate"]) * w
    A[1, 2] += rng.uniform(-AUG["translate"], AUG["translate"]) * h
    M = A @ M

    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jitter = rng.uniform(-AUG["perspective"], AUG["perspective"], (4, 2)) * [w, h]
    M = cv2.getPerspectiveTransform(corners, np.float32(corners + jitter)) @ M

    return M, w, h


def warp_boxes(boxes, M, w, h):
    out = []
    for c, x1, y1, x2, y2 in boxes:
        pts = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
        pts = cv2.perspectiveTransform(pts, M).reshape(-1, 2)
        bx1, by1 = pts.min(0)
        bx2, by2 = pts.max(0)
        full = (bx2 - bx1) * (by2 - by1)
        cx1, cy1, cx2, cy2 = max(bx1, 0), max(by1, 0), min(bx2, w), min(by2, h)
        if cx2 - cx1 < 4 or cy2 - cy1 < 4:
            continue
        if (cx2 - cx1) * (cy2 - cy1) >= AUG["min_visible"] * full:
            out.append((c, cx1, cy1, cx2, cy2))
    return out


# ---------------------------------------------------------------- photometric

def photometric(image, rng):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-AUG["hue"], AUG["hue"])) % 180
    hsv[..., 1] *= rng.uniform(*AUG["saturation"])
    hsv[..., 2] *= rng.uniform(*AUG["brightness"])
    image = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)

    mean = image.mean()
    image = np.clip((image.astype(np.float32) - mean) * rng.uniform(*AUG["contrast"]) + mean, 0, 255)

    if rng.random() < AUG["blur_p"]:
        k = int(rng.choice([3, 5]))
        image = cv2.GaussianBlur(image, (k, k), 0)
    if rng.random() < AUG["noise_p"]:
        image = image + rng.normal(0, rng.uniform(3, 10), image.shape)

    return np.clip(image, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- main

def augment(image, boxes, rng):
    """image: BGR array, boxes: [(class, x1, y1, x2, y2)] in pixels."""
    image, boxes = copy_paste(image, boxes, rng)
    M, w, h = random_transform(image.shape[1], image.shape[0], rng)
    image = cv2.warpPerspective(image, M, (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=FILL)
    boxes = warp_boxes(boxes, M, w, h)
    return photometric(image, rng), boxes


def save_preview(samples, path, cols=4, tile=400):
    rows = (len(samples) + cols - 1) // cols
    grid = Image.new("RGB", (cols * tile, rows * tile), "white")
    for i, (image, labels) in enumerate(samples):
        t = draw_boxes(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), labels)
        t.thumbnail((tile, tile))
        grid.paste(t, ((i % cols) * tile, (i // cols) * tile))
    grid.save(path)
    print(f"Preview saved to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=NUM_AUGMENTED, help="number of images to generate")
    parser.add_argument("--seed", type=int, default=None, help="random seed for reproducible output")
    parser.add_argument("--out", type=str, default=str(AUGMENTED_DIR), help="output folder")
    parser.add_argument("--preview", action="store_true", help="save a grid of the first 8 samples")
    args = parser.parse_args()

    if not RAW_LABELS.exists():
        raise FileNotFoundError(f"{RAW_LABELS} not found - run `python -m surgical_cv.label` first")

    out_dir = type(AUGMENTED_DIR)(args.out)
    shutil.rmtree(out_dir, ignore_errors=True)  # don't mix with images from a previous run
    out_dir.mkdir(parents=True)

    rng = np.random.default_rng(args.seed)
    source = cv2.imread(str(RAW_IMAGE))
    h, w = source.shape[:2]
    source_boxes = yolo_to_xyxy(read_labels(RAW_LABELS), w, h)

    previews = []
    for i in range(args.count):
        image, boxes = augment(source, source_boxes, rng)
        labels = xyxy_to_yolo(boxes, image.shape[1], image.shape[0])
        cv2.imwrite(str(out_dir / f"augmented_{i}.jpg"), image,
                    [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(*AUG["jpeg_quality"]))])
        write_labels(out_dir / f"augmented_{i}.txt", labels)
        if args.preview and i < 8:
            previews.append((image, labels))

    print(f"Created {args.count} labelled images in {out_dir}")
    if previews:
        save_preview(previews, DATA_DIR / "augmented_preview.jpg")


if __name__ == "__main__":
    main()

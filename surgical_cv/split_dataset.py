"""Step 3: split augmented images/labels into train/val and write dataset.yaml."""
import random
import shutil

from surgical_cv.config import (
    AUGMENTED_DIR,
    CLASS_NAMES,
    DATASET_DIR,
    DATASET_YAML,
    TRAIN_SPLIT,
)

FOLDERS = {
    "train_img": DATASET_DIR / "images" / "train",
    "val_img": DATASET_DIR / "images" / "val",
    "train_label": DATASET_DIR / "labels" / "train",
    "val_label": DATASET_DIR / "labels" / "val",
}


def move_files(file_list, img_dest, label_dest):
    for file in file_list:
        img_path = AUGMENTED_DIR / file
        label_path = img_path.with_suffix(".txt")

        if img_path.exists():
            shutil.move(str(img_path), str(img_dest))
            print(f"Moved image: {img_path}")
        else:
            print(f"Image not found: {img_path}")

        if label_path.exists():
            shutil.move(str(label_path), str(label_dest))
            print(f"Moved label: {label_path}")
        else:
            print(f"Label not found: {label_path}")


def write_dataset_yaml():
    names = ", ".join(f'"{n}"' for n in CLASS_NAMES)
    DATASET_YAML.write_text(
        f"path: {DATASET_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: [{names}]\n"
    )
    print(f"dataset.yaml created at {DATASET_YAML}")


def main():
    shutil.rmtree(DATASET_DIR, ignore_errors=True)  # don't mix with a previous split
    for path in FOLDERS.values():
        path.mkdir(parents=True, exist_ok=True)

    files = [f.name for f in AUGMENTED_DIR.glob("*.jpg")]
    random.shuffle(files)

    split_idx = int(TRAIN_SPLIT * len(files))
    move_files(files[:split_idx], FOLDERS["train_img"], FOLDERS["train_label"])
    move_files(files[split_idx:], FOLDERS["val_img"], FOLDERS["val_label"])
    print("Dataset organized successfully!")

    write_dataset_yaml()


if __name__ == "__main__":
    main()

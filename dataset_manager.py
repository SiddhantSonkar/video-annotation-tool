from pathlib import Path
import shutil
import yaml
import cv2


class DatasetManager:
    def __init__(self, dataset_dir: Path):
        self.dataset_dir = Path(dataset_dir)
        self.images_dir = self.dataset_dir / "images"
        self.labels_dir = self.dataset_dir / "labels"

        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.labels_dir.mkdir(parents=True, exist_ok=True)

    def count_samples(self) -> int:
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        return sum(
            1 for p in self.images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        )

    def save_sample(self, frame, xyxy, class_id: int, sample_id: int) -> Path:
        """
        Saves the frame and a YOLO normalized bounding-box label.
        xyxy = [x1, y1, x2, y2]
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(float, xyxy)

        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w - 1))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h - 1))

        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid bounding box.")

        xc = ((x1 + x2) / 2) / w
        yc = ((y1 + y2) / 2) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h

        stem = f"sample_{sample_id:06d}"
        image_path = self.images_dir / f"{stem}.jpg"
        label_path = self.labels_dir / f"{stem}.txt"

        ok = cv2.imwrite(str(image_path), frame)
        if not ok:
            raise IOError(f"Could not write image: {image_path}")

        label_path.write_text(
            f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n",
            encoding="utf-8",
        )

        return image_path


def build_combined_dataset(original_dir: Path, feedback_dir: Path, output_dir: Path, class_names):
    """
    Creates a train/val dataset containing:
      - original training data
      - human-feedback data

    The original validation set is kept as validation data.
    Human-feedback images are added to training.
    """
    original_dir = Path(original_dir)
    feedback_dir = Path(feedback_dir)
    output_dir = Path(output_dir)

    for sub in [
        output_dir / "images" / "train",
        output_dir / "images" / "val",
        output_dir / "labels" / "train",
        output_dir / "labels" / "val",
    ]:
        sub.mkdir(parents=True, exist_ok=True)

    def copy_pairs(src_images, src_labels, dst_images, dst_labels, prefix):
        if not src_images.exists():
            return 0

        count = 0
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

        for img in src_images.iterdir():
            if not img.is_file() or img.suffix.lower() not in extensions:
                continue

            label = src_labels / f"{img.stem}.txt"
            if not label.exists():
                continue

            new_stem = f"{prefix}_{img.stem}"
            shutil.copy2(img, dst_images / f"{new_stem}{img.suffix.lower()}")
            shutil.copy2(label, dst_labels / f"{new_stem}.txt")
            count += 1

        return count

    original_train = original_dir / "images" / "train"
    original_val = original_dir / "images" / "val"
    original_train_labels = original_dir / "labels" / "train"
    original_val_labels = original_dir / "labels" / "val"

    feedback_images = feedback_dir / "images"
    feedback_labels = feedback_dir / "labels"

    n1 = copy_pairs(
        original_train, original_train_labels,
        output_dir / "images" / "train",
        output_dir / "labels" / "train",
        "original"
    )

    n2 = copy_pairs(
        original_val, original_val_labels,
        output_dir / "images" / "val",
        output_dir / "labels" / "val",
        "original_val"
    )

    n3 = copy_pairs(
        feedback_images, feedback_labels,
        output_dir / "images" / "train",
        output_dir / "labels" / "train",
        "feedback"
    )

    yaml_path = output_dir / "data.yaml"
    data = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": class_names,
    }

    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    return yaml_path, {
        "original_train": n1,
        "original_val": n2,
        "feedback": n3,
    }

import threading
from pathlib import Path
from ultralytics import YOLO

from dataset_manager import build_combined_dataset
import config


class Trainer:
    def __init__(self, model_path, class_names):
        self.model_path = str(model_path)
        self.class_names = class_names
        self.running = False
        self.thread = None
        self.last_error = None
        self.last_message = ""

    def start(self, feedback_dir: Path, on_done=None):
        if self.running:
            return False

        self.running = True
        self.last_error = None
        self.thread = threading.Thread(
            target=self._run,
            args=(feedback_dir, on_done),
            daemon=True,
        )
        self.thread.start()
        return True

    def _run(self, feedback_dir, on_done):
        try:
            if config.ORIGINAL_DATASET_DIR is None:
                # Fallback: train directly on feedback data.
                # For production, use ORIGINAL_DATASET_DIR to avoid forgetting.
                data_yaml = self._make_feedback_yaml(feedback_dir)
            else:
                combined_dir = Path("combined_training_dataset")
                data_yaml, counts = build_combined_dataset(
                    config.ORIGINAL_DATASET_DIR,
                    feedback_dir,
                    combined_dir,
                    self.class_names,
                )
                self.last_message = (
                    f"Combined dataset: {counts['original_train']} original train, "
                    f"{counts['original_val']} original val, "
                    f"{counts['feedback']} human feedback samples."
                )

            model = YOLO(self.model_path)

            model.train(
                data=str(data_yaml),
                epochs=config.TRAINING_EPOCHS,
                imgsz=config.IMG_SIZE,
                batch=config.TRAINING_BATCH,
                workers=config.TRAINING_WORKERS,
                device=config.TRAINING_DEVICE,
                project=str(config.TRAINING_OUTPUT_DIR),
                name="human_feedback_finetune",
                exist_ok=True,
                pretrained=True,
                patience=10,
                save=True,
            )

            # Ultralytics normally writes the best model here.
            candidate = (
                config.TRAINING_OUTPUT_DIR
                / "human_feedback_finetune"
                / "weights"
                / "best.pt"
            )

            if candidate.exists():
                # We deliberately DO NOT overwrite the currently running model
                # automatically. The main app can ask the user to reload it.
                self.last_message += f"\nNew model created: {candidate}"

            if on_done:
                on_done(True, self.last_message)

        except Exception as exc:
            self.last_error = str(exc)
            if on_done:
                on_done(False, str(exc))
        finally:
            self.running = False

    def _make_feedback_yaml(self, feedback_dir):
        import yaml

        data = {
            "path": str(Path(feedback_dir).resolve()),
            "train": "images",
            "val": "images",
            "names": self.class_names,
        }

        path = Path(feedback_dir) / "data.yaml"
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        return path

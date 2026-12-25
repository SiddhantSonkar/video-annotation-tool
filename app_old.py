import time
from pathlib import Path

import cv2
from ultralytics import YOLO

import config
from dataset_manager import DatasetManager
from trainer import Trainer


WINDOW_NAME = "YOLO Human-in-the-Loop Active Learning"

# Keyboard controls:
# Y = YES, prediction is correct
# N = NO, prediction is wrong
# S = SKIP this uncertain frame
# R = reload the latest trained model
# Q = quit
# C = capture/confirm current box as YES
# M = switch camera/video source is not implemented; edit SOURCE in config.py


class HumanInLoopApp:
    def __init__(self):
        self.model_path = Path(config.MODEL_PATH)
        self.model = YOLO(str(self.model_path))

        self.class_names = self._get_class_names()
        self.dataset = DatasetManager(config.DATASET_DIR)
        self.trainer = Trainer(self.model_path, self.class_names)

        self.cap = cv2.VideoCapture(config.SOURCE)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open SOURCE={config.SOURCE}. "
                "Check config.py, camera permissions, or video path."
            )

        self.frame_number = 0
        self.last_saved_frame = -999999
        self.sample_count = self.dataset.count_samples()

        self.pending = None
        self.pending_frame = None
        self.pending_detections = []
        self.current_frame = None
        self.current_detections = []

        self.hold_box_active = False
        self.hold_box_locked = False
        self.copied_box_dimensions = None
        self.copied_class_id = 0
        self.copied_class_name = "Job"

        self.history_stack = []
        self.history_index = -1
        self.saved_live_pending = None
        self.saved_live_pending_frame = None
        self.saved_live_pending_detections = []
        self.saved_live_manual_box = None

        self.message = "Starting..."
        self.training_message = ""
        self.last_training_time = 0

        self.mouse_down = False
        self.mouse_start = None
        self.manual_box = None

        cv2.namedWindow(WINDOW_NAME)
        cv2.setMouseCallback(WINDOW_NAME, self.mouse_callback)

    def _get_class_names(self):
        names = self.model.names
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        return {i: str(v) for i, v in enumerate(names)}

    def mouse_callback(self, event, x, y, flags, param):
        if self.hold_box_active:
            if event == cv2.EVENT_LBUTTONDOWN:
                self.hold_box_locked = not self.hold_box_locked
                if self.hold_box_locked:
                    self.message = "Box locked. Press Y to save, Right Arrow to step."
                else:
                    self.message = "Box following mouse. Click to lock/paste."
            elif event == cv2.EVENT_MOUSEMOVE:
                if not self.hold_box_locked and self.copied_box_dimensions is not None:
                    w, h = self.copied_box_dimensions
                    self.manual_box = [
                        x - w / 2,
                        y - h / 2,
                        x + w / 2,
                        y + h / 2,
                    ]
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            self.mouse_down = True
            self.mouse_start = (x, y)
            self.manual_box = None

            # If playing, freeze on this frame and enter review mode
            if self.pending is None and self.current_frame is not None:
                self.pending_frame = self.current_frame.copy()
                self.pending_detections = list(self.current_detections)
                default_name = self.class_names.get(0, "Class 0")
                self.pending = {
                    "box": [0, 0, 0, 0],
                    "conf": 0.0,
                    "class_id": 0,
                    "name": default_name,
                }
                self.message = "Freezing frame. Draw box and press Y to save."

        elif event == cv2.EVENT_MOUSEMOVE and self.mouse_down:
            x0, y0 = self.mouse_start
            self.manual_box = [
                min(x0, x),
                min(y0, y),
                max(x0, x),
                max(y0, y),
            ]

        elif event == cv2.EVENT_LBUTTONUP:
            self.mouse_down = False
            if self.mouse_start is not None:
                x0, y0 = self.mouse_start
                box = [
                    min(x0, x),
                    min(y0, y),
                    max(x0, x),
                    max(y0, y),
                ]

                if abs(box[2] - box[0]) > 5 and abs(box[3] - box[1]) > 5:
                    self.manual_box = box
                    self.message = "Box drawn. Press Y to save or S/N to discard/resume."

    def run(self):
        print("\nYOLO Human-in-the-Loop")
        print("----------------------")
        print("Y = accept prediction / save current box")
        print("N = reject prediction")
        print("S = skip / resume play")
        print("Space = Pause / Resume play")
        print("F = hold/propagate current box")
        print("Left Arrow / A = step back in history")
        print("Right Arrow / D = step next frame / step forward in history")
        print("R = reload latest trained model")
        print("Q = quit")
        print("Mouse drag = manually draw a box or click to pause & draw\n")

        while True:
            if self.pending is None:
                ok, frame = self.cap.read()
                if not ok:
                    print("Video ended or frame could not be read.")
                    break

                self.frame_number += 1
                self.current_frame = frame.copy()

                results = self.model.predict(
                    source=frame,
                    conf=config.INFERENCE_CONF,
                    imgsz=config.IMG_SIZE,
                    verbose=False,
                )

                self.current_detections = self.extract_detections(results)
                best = max(self.current_detections, key=lambda d: d["conf"], default=None)

                if best is not None and best["conf"] < config.CONFIDENCE_TO_ASK:
                    if (
                        self.frame_number - self.last_saved_frame
                        >= config.MIN_FRAMES_BETWEEN_SAMPLES
                    ):
                        self.pending = best
                        self.pending_detections = list(self.current_detections)
                        self.pending_frame = frame.copy()
                        self.manual_box = None
                        self.message = (
                            f"Uncertain: {best['name']} {best['conf'] * 100:.1f}% | "
                            "Y=YES N=NO S=SKIP"
                        )
            else:
                frame = self.pending_frame if self.pending_frame is not None else self.current_frame
                self.current_detections = self.pending_detections

            display = frame.copy()

            # Draw normal detections
            for d in self.current_detections:
                # Always hide the pending detection from the normal detections list to avoid duplicate drawing
                if self.pending is not None and d["box"] == self.pending["box"]:
                    continue

                x1, y1, x2, y2 = map(int, d["box"])
                text = f"{d['name']} {d['conf'] * 100:.1f}%"

                cv2.rectangle(display, (x1, y1), (x2, y2), (255, 255, 255), 2)
                cv2.putText(
                    display,
                    text,
                    (x1, max(25, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )

            # Draw pending human-review box.
            if self.pending is not None:
                box = self.manual_box or self.pending["box"]
                x1, y1, x2, y2 = map(int, box)

                if self.hold_box_active:
                    color = (0, 255, 0) if self.hold_box_locked else (0, 255, 255)
                    thickness = 3 if self.hold_box_locked else 2
                    cv2.rectangle(display, (x1, y1), (x2, y2), color, thickness)
                    state_str = "LOCKED" if self.hold_box_locked else "MOVE"
                    review_text = f"HOLD BOX [{state_str}]: {self.pending['name']}"
                else:
                    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 255), 3)
                    if self.history_index != -1:
                        review_text = f"HISTORY: {self.pending['name']}"
                    else:
                        review_text = (
                            f"REVIEW: {self.pending['name']} "
                            f"{self.pending['conf'] * 100:.1f}%"
                        )

                cv2.putText(
                    display,
                    review_text,
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (0, 255, 255),
                    2,
                )

                if self.hold_box_active:
                    help_text = "Click=Lock/Unlock | Y=Save | Right Arrow/D=Step | F=Exit"
                elif self.history_index != -1:
                    help_text = "Left/Right Arrow (A/D) = Navigate History | Y=Overwrite | Space=Resume"
                else:
                    help_text = "Y=YES  N=NO  S=SKIP  |  Space=Resume  |  Drag mouse to correct"

                cv2.putText(
                    display,
                    help_text,
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                )

            # Status panel.
            cv2.putText(
                display,
                f"Verified samples: {self.sample_count}",
                (20, display.shape[0] - 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

            status = self.training_message or self.message
            cv2.putText(
                display,
                status[:110],
                (20, display.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

            cv2.imshow(WINDOW_NAME, display)

            code = cv2.waitKeyEx(1)
            key = code & 0xFF if code != -1 else -1

            # Check arrow virtual keys
            is_right_arrow = (code == 2555904 or code == 65363 or code == 0xFF53 or code == 83 or code == 0x270000)
            is_left_arrow = (code == 2424832 or code == 2490368 or code == 65361 or code == 0xFF51 or code == 81 or code == 0x250000)

            if key == ord("q"):
                break
            elif key == ord("y"):
                self.accept_pending()
            elif key == ord("n"):
                self.reject_pending()
            elif key == ord("s"):
                self.skip_pending()
            elif code == 32:  # Space key
                self.toggle_manual_pause()
            elif key == ord("f"):
                self.toggle_hold_box()
            elif is_left_arrow or key == ord("a"):
                self.step_prev_history()
            elif is_right_arrow or key == ord("d"):
                if self.history_index != -1:
                    self.step_next_history()
                else:
                    self.step_next_frame()
            elif key == ord("r"):
                self.reload_latest_model()

        self.cap.release()
        cv2.destroyAllWindows()

    def extract_detections(self, results):
        detections = []

        if not results:
            return detections

        result = results[0]
        if result.boxes is None:
            return detections

        names = self.class_names

        for box, conf, cls in zip(
            result.boxes.xyxy.cpu().numpy(),
            result.boxes.conf.cpu().numpy(),
            result.boxes.cls.cpu().numpy(),
        ):
            cls_id = int(cls)
            detections.append(
                {
                    "box": box.tolist(),
                    "conf": float(conf),
                    "class_id": cls_id,
                    "name": names.get(cls_id, str(cls_id)),
                }
            )

        return detections

    def accept_pending(self):
        if self.pending is None:
            return

        box = self.manual_box or self.pending["box"]
        frame = self.pending_frame if self.pending_frame is not None else self.current_frame

        try:
            if self.history_index != -1:
                # Overwrite history sample!
                hist = self.history_stack[self.history_index]
                target_sample_id = hist["sample_id"]
                image_path = self.dataset.save_sample(
                    frame=frame,
                    xyxy=box,
                    class_id=self.pending["class_id"],
                    sample_id=target_sample_id,
                )
                # Update box in stack
                hist["box"] = list(box)
                self.message = f"Overwrote history sample {target_sample_id}."
            else:
                self.sample_count += 1

                image_path = self.dataset.save_sample(
                    frame=frame,
                    xyxy=box,
                    class_id=self.pending["class_id"],
                    sample_id=self.sample_count,
                )

                self.last_saved_frame = self.frame_number
                
                # Add to history stack
                self.history_stack.append({
                    "frame": frame.copy(),
                    "box": list(box),
                    "frame_number": self.frame_number,
                    "sample_id": self.sample_count,
                    "class_id": self.pending["class_id"],
                    "name": self.pending["name"]
                })
                if len(self.history_stack) > 100:
                    self.history_stack.pop(0)

                # If in propagation mode, keep state persistent so we can step/place again
                if self.hold_box_active:
                    self.message = f"Saved sample {self.sample_count}. Press Right Arrow (or 'd') to step."
                else:
                    self.message = f"Saved: {image_path.name}"
                    self.pending = None
                    self.pending_frame = None
                    self.pending_detections = []
                    self.manual_box = None

            if self.sample_count % config.TRAIN_AFTER_SAMPLES == 0:
                self.start_training()

        except Exception as exc:
            self.message = f"Save error: {exc}"

    def reject_pending(self):
        if self.pending is None:
            return

        self.message = "Rejected prediction. No sample saved."
        self.pending = None
        self.pending_frame = None
        self.pending_detections = []
        self.manual_box = None
        self.hold_box_active = False
        self.hold_box_locked = False
        self.history_index = -1

    def skip_pending(self):
        if self.pending is None:
            return

        self.message = "Skipped."
        self.pending = None
        self.pending_frame = None
        self.pending_detections = []
        self.manual_box = None
        self.hold_box_active = False
        self.hold_box_locked = False
        self.history_index = -1

    def toggle_manual_pause(self):
        if self.history_index != -1:
            # Exit history view and resume play
            self.history_index = -1
            self.pending = None
            self.pending_frame = None
            self.pending_detections = []
            self.manual_box = None
            self.hold_box_active = False
            self.hold_box_locked = False
            self.message = "Resumed live play."
            return

        if self.pending is None:
            if self.current_frame is not None:
                self.pending_frame = self.current_frame.copy()
                self.pending_detections = list(self.current_detections)
                default_name = self.class_names.get(0, "Class 0")
                self.pending = {
                    "box": [0, 0, 0, 0],
                    "conf": 0.0,
                    "class_id": 0,
                    "name": default_name,
                }
                self.manual_box = None
                self.message = "MANUAL PAUSE. Draw a box and press Y to save, or Space to resume."
        else:
            self.skip_pending()

    def toggle_hold_box(self):
        if self.hold_box_active:
            self.hold_box_active = False
            self.hold_box_locked = False
            self.pending = None
            self.pending_frame = None
            self.pending_detections = []
            self.manual_box = None
            self.message = "Hold box propagation deactivated."
        else:
            box = self.manual_box or (self.pending["box"] if self.pending is not None else None)
            if box is not None and abs(box[2] - box[0]) > 2 and abs(box[3] - box[1]) > 2:
                self.hold_box_active = True
                self.hold_box_locked = False
                self.copied_box_dimensions = (box[2] - box[0], box[3] - box[1])
                if self.pending is not None:
                    self.copied_class_id = self.pending["class_id"]
                    self.copied_class_name = self.pending["name"]
                else:
                    self.copied_class_id = 0
                    self.copied_class_name = self.class_names.get(0, "Class 0")

                if self.pending is None and self.current_frame is not None:
                    self.pending_frame = self.current_frame.copy()
                    self.pending_detections = list(self.current_detections)
                    self.pending = {
                        "box": list(box),
                        "conf": 0.0,
                        "class_id": self.copied_class_id,
                        "name": self.copied_class_name,
                    }
                
                self.manual_box = list(box)
                self.message = "Hold box active. Drag to position, Click to lock/paste, Right Arrow to step."
            else:
                self.message = "No valid box to hold. Draw a box first, then press F."

    def step_next_frame(self):
        if self.pending is None:
            return

        ok, frame = self.cap.read()
        if not ok:
            self.message = "End of video or camera feed lost."
            return

        self.frame_number += 1
        self.current_frame = frame.copy()
        self.pending_frame = frame.copy()

        results = self.model.predict(
            source=frame,
            conf=config.INFERENCE_CONF,
            imgsz=config.IMG_SIZE,
            verbose=False,
        )
        self.current_detections = self.extract_detections(results)
        self.pending_detections = list(self.current_detections)
        self.hold_box_locked = False

        if self.hold_box_active:
            self.pending = {
                "box": [0, 0, 0, 0],
                "conf": 0.0,
                "class_id": self.copied_class_id,
                "name": self.copied_class_name,
            }
            self.message = "Stepped to next frame. Move mouse to position and Click to lock."
        else:
            self.pending = None
            self.message = f"Stepped to frame {self.frame_number}."

    def step_prev_history(self):
        if len(self.history_stack) == 0:
            self.message = "No annotated history to review."
            return

        # If we are in live mode, save the current live state before entering history view
        if self.history_index == -1:
            self.saved_live_pending = self.pending
            self.saved_live_pending_frame = self.pending_frame.copy() if self.pending_frame is not None else None
            self.saved_live_pending_detections = list(self.pending_detections) if self.pending_detections is not None else []
            self.saved_live_manual_box = list(self.manual_box) if self.manual_box is not None else None
            
            self.history_index = len(self.history_stack) - 1
        else:
            if self.history_index > 0:
                self.history_index -= 1
            else:
                self.message = "Already at the oldest history sample."
                return

        self.load_history_item()

    def step_next_history(self):
        if self.history_index == -1:
            return

        if self.history_index < len(self.history_stack) - 1:
            self.history_index += 1
            self.load_history_item()
        else:
            # Restore live view
            self.history_index = -1
            self.pending = self.saved_live_pending
            self.pending_frame = self.saved_live_pending_frame
            self.pending_detections = self.saved_live_pending_detections
            self.manual_box = self.saved_live_manual_box
            
            # Clean up live state copies
            self.saved_live_pending = None
            self.saved_live_pending_frame = None
            self.saved_live_pending_detections = []
            self.saved_live_manual_box = None
            self.message = "Returned to active review/live play."

    def load_history_item(self):
        hist = self.history_stack[self.history_index]
        self.pending_frame = hist["frame"].copy()
        self.manual_box = list(hist["box"])
        self.pending = {
            "box": list(hist["box"]),
            "conf": 1.0,
            "class_id": hist["class_id"],
            "name": hist["name"],
        }
        self.pending_detections = []
        self.message = f"HISTORY REVIEW: Sample {hist['sample_id']} (Frame {hist['frame_number']}). Press Space to exit, Y to correct."

    def start_training(self):
        if self.trainer.running:
            self.training_message = "Training already running..."
            return

        self.training_message = "Training started in background..."

        self.trainer.start(
            feedback_dir=config.DATASET_DIR,
            on_done=self.training_finished,
        )

    def training_finished(self, success, message):
        # Callback runs from training thread. Keep it simple.
        self.training_message = (
            "Training finished. Press R to load new best.pt."
            if success
            else f"Training failed: {message[:90]}"
        )

    def reload_latest_model(self):
        candidate = (
            config.TRAINING_OUTPUT_DIR
            / "human_feedback_finetune"
            / "weights"
            / "best.pt"
        )

        if not candidate.exists():
            self.message = f"No trained model found at {candidate}"
            return

        try:
            self.model = YOLO(str(candidate))
            self.class_names = self._get_class_names()
            self.message = f"Loaded new model: {candidate}"
        except Exception as exc:
            self.message = f"Reload failed: {exc}"

    @property
    def current_frame(self):
        # The current frame is set just before inference in run().
        return self._current_frame

    @current_frame.setter
    def current_frame(self, value):
        self._current_frame = value


if __name__ == "__main__":
    HumanInLoopApp().run()

from pathlib import Path

# -----------------------------
# MODEL / INPUT
# -----------------------------
MODEL_PATH = "best_ftuned.pt"          # Your existing YOLO model
SOURCE = ""                     # 0 = webcam, or "video.mp4"
CONFIDENCE_TO_ASK = 0.80        # Ask human when best detection is below this
INFERENCE_CONF = 0.15
IMG_SIZE = 640

# -----------------------------
# HUMAN-IN-THE-LOOP
# -----------------------------
# After this many verified YES samples, a training job is started.
# (Not used in pure manual annotator)
TRAIN_AFTER_SAMPLES = 100

# Only collect one human-confirmed sample every N frames.
MIN_FRAMES_BETWEEN_SAMPLES = 15

# -----------------------------
# COLLECTED DATASET
# -----------------------------
DATASET_DIR = None
COLLECTED_IMAGES = None
COLLECTED_LABELS = None

# -----------------------------
# OPTIONAL ORIGINAL DATASET
# -----------------------------
# Strongly recommended:
# Put your existing dataset here so fine-tuning does not forget the
# old examples.
#
# Expected structure:
#
# original_dataset/
#   images/
#       train/
#       val/
#   labels/
#       train/
#       val/
#   data.yaml
#
# Set to None if you do not want automatic merging.
ORIGINAL_DATASET_DIR = None
# Example:
# ORIGINAL_DATASET_DIR = Path(r"C:\Users\Admin\Desktop\MyDataset")

# -----------------------------
# TRAINING
# -----------------------------
TRAINING_OUTPUT_DIR = Path("training_runs")
TRAINING_EPOCHS = 30
TRAINING_BATCH = 4
TRAINING_WORKERS = 0           # 0 is safest on Windows
TRAINING_DEVICE = "cpu"       # Change to 0 if you have an NVIDIA GPU

# The collected dataset uses the class IDs from your existing YOLO model.
# For a single-class project, 0 is usually correct.
# If you have multiple classes, the model's predicted class ID is saved.

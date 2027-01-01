# YOLO Human-in-the-Loop Active Learning

This application runs YOLO on a live webcam/video, asks a human to verify
low-confidence detections, saves verified images + YOLO labels, and starts
fine-tuning after a configurable number of verified samples.

## 1. Install

Create/activate your virtual environment and run:

    pip install -r requirements.txt

## 2. Configure

Open `config.py`.

Set:

    MODEL_PATH = r"C:\path\to\your\best.pt"

For webcam:

    SOURCE = 0

For a video:

    SOURCE = r"C:\path\to\video.mp4"

For your project, consider:

    CONFIDENCE_TO_ASK = 0.80
    TRAIN_AFTER_SAMPLES = 100

## 3. Run

    python app.py

Keyboard:

    Y = prediction is correct, save it
    N = prediction is wrong, discard it
    S = skip
    R = load latest trained model
    Q = quit

When an uncertain prediction is shown, you can drag the mouse over the
video to draw a corrected bounding box. Then press Y.

## 4. Important: preserve the original dataset

For serious training, set:

    ORIGINAL_DATASET_DIR = Path(r"C:\path\to\original_dataset")

Expected original dataset:

    original_dataset/
        images/
            train/
            val/
        labels/
            train/
            val/
        data.yaml

The application then creates a combined dataset:

    original training images
             +
    human-confirmed images
             ↓
       fine-tune YOLO

This is much safer than training only on the new feedback images, because
training only on new images can cause the model to forget older cases.

## 5. Training behavior

Every `TRAIN_AFTER_SAMPLES` accepted samples, a background training job starts.

The current model keeps running while training occurs.

After training finishes:

    Press R

to load:

    training_runs/human_feedback_finetune/weights/best.pt

The program deliberately does not replace the currently running model
automatically. This gives you a chance to inspect the new model first.

## 6. Important limitation

The current application asks about the highest-confidence detection when
its confidence is below `CONFIDENCE_TO_ASK`.

For multi-object scenes, a production version should support reviewing
each detection individually and should include an explicit "wrong class"
workflow.

Also, confidence is not the same thing as correctness. A 40% prediction
does not mean "the model knows it is 40% wrong"; it is only the model's
confidence score.

## 7. Screenshots

### Project Setup
Select the input video file and the output folder where YOLO-format annotations will be saved.

![Project Setup — Select Video and Save Location](images/01.png)

### Video Frame Annotator
Main annotation workspace with playback controls, bounding boxes (`CAR`, `PERSON`, `SIGN`), class management, and navigation/editing hotkeys.

![Video Frame Annotator (CVAT-Style)](images/02.png)

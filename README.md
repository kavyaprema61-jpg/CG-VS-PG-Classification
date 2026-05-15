# CG vs PG (binary image classification)

This project trains a **CG vs PG** classifier on the provided dataset folder `DATASET-2-CLASS/`.

## Dataset layout (data collection)

Your current structure is:

```text
DATASET-2-CLASS/
  CG/   # class 0
  PG/   # class 1
```

Observed counts in your workspace: **5000 images in `CG`** and **5000 images in `PG`** (balanced classes).

## Project structure

```text
CG VS PG/
  DATASET-2-CLASS/          # raw images (already collected)
  src/
    config.py               # paths + hyperparameters
    dataset.py              # preprocessing + train/val/test split
    model.py                # MobileNetV2 binary head
    train.py                # model training (transfer learning)
    evaluate.py             # metrics + confusion matrix
  app/
    flask_app.py            # Flask frontend to test new images
    main_app.py             # Flask entrypoint alias
    templates/index.html    # Flask template
    static/flask.css        # frontend styles
  models/                   # saved model + class label file (created by training)
  artifacts/
    plots/                  # training curves + confusion matrix plots
    reports/                # JSON metrics + classification report
  requirements.txt
  README.md
```

## Model choice (why MobileNetV2 + transfer learning)

For **2-class image classification** with a few thousand images per class, a strong default is:

- **MobileNetV2 (ImageNet weights) + small classifier head**
- **Pros**: fast training, low overfitting risk vs huge models, good accuracy on natural images
- **Anti-overfitting controls used here**: frozen backbone, dropout, early stopping, learning-rate reduction, stratified split

If you later need more accuracy and have GPU time, common upgrades are **EfficientNet-B0/B1** or **ViT** fine-tuning.

## Setup

1) Create a virtual environment (recommended).

2) Install dependencies:

```bash
pip install -r requirements.txt
```

This project uses **PyTorch + torchvision** (works well on current Python versions, including newer releases).

## Train

```bash
python -m src.train
```

Outputs:

- `models/best_cg_vs_pg.pt`
- `models/class_names.txt`
- `artifacts/reports/dataset_split.json`
- `artifacts/reports/training_history.json`
- `artifacts/plots/train_val_curves.png` (use this to check underfit/overfit)

### How to read underfitting / overfitting from `train_val_curves.png`

- **Underfit**: both train and validation metrics are poor / plateau low.
- **Overfit**: train keeps improving while validation worsens or stalls with a large gap.
- **Good fit**: train and validation track closely and validation loss is near its best when early stopping triggers.

## Evaluate (test set metrics)

```bash
python -m src.evaluate
```

Writes:

- `artifacts/reports/test_metrics.json` (accuracy, precision, recall, F1)
- `artifacts/reports/classification_report.txt`
- `artifacts/plots/confusion_matrix_test.png`

## Frontend (test new data)

```bash
python app/flask_app.py
```

Then open `http://127.0.0.1:5000/`, upload an image, and the app prints predicted class and probabilities.

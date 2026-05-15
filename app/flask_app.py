from __future__ import annotations

import sys
from pathlib import Path

import torch
from flask import Flask, abort, render_template, request, send_file, url_for
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODEL_PATH, PLOTS_DIR, REPORTS_DIR, VAL_TEST_TRANSFORMS
from src.model import load_model


app = Flask(__name__, template_folder="templates", static_folder="static")


def build_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((VAL_TEST_TRANSFORMS["resize"], VAL_TEST_TRANSFORMS["resize"])),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=VAL_TEST_TRANSFORMS["normalize_mean"],
                std=VAL_TEST_TRANSFORMS["normalize_std"],
            ),
        ]
    )


def load_classifier():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

    model, class_names, metadata = load_model(MODEL_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return model, device, class_names, build_transform(), metadata


MODEL, DEVICE, CLASS_NAMES, TRANSFORM, METADATA = load_classifier()
CONFUSION_MATRIX_PATH = PLOTS_DIR / "confusion_matrix_test.png"
ROC_CURVE_PATH = PLOTS_DIR / "roc_curve_test.png"
PR_CURVE_PATH = PLOTS_DIR / "pr_curve_test.png"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.txt"


def predict_image(image: Image.Image) -> dict[str, float | str]:
    x = TRANSFORM(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = MODEL(x).squeeze(1)
        prob_pg = float(torch.sigmoid(logits)[0].item())

    prob_cg = 1.0 - prob_pg
    pred_idx = 1 if prob_pg >= 0.5 else 0
    prediction = CLASS_NAMES[pred_idx]
    confidence = max(prob_cg, prob_pg)

    return {
        "prediction": prediction,
        "confidence": confidence,
        "prob_cg": prob_cg,
        "prob_pg": prob_pg,
    }


@app.route("/artifacts/confusion-matrix")
def confusion_matrix_image():
    if not CONFUSION_MATRIX_PATH.exists():
        abort(404)
    return send_file(CONFUSION_MATRIX_PATH, mimetype="image/png")


@app.route("/artifacts/roc-curve")
def roc_curve_image():
    if not ROC_CURVE_PATH.exists():
        abort(404)
    return send_file(ROC_CURVE_PATH, mimetype="image/png")


@app.route("/artifacts/pr-curve")
def pr_curve_image():
    if not PR_CURVE_PATH.exists():
        abort(404)
    return send_file(PR_CURVE_PATH, mimetype="image/png")


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    classification_report_text = None

    if request.method == "POST":
        file = request.files.get("image")
        if file is None or file.filename == "":
            error = "Choose an image file first."
        else:
            try:
                image = Image.open(file.stream).convert("RGB")
                result = predict_image(image)
            except UnidentifiedImageError:
                error = "The uploaded file is not a supported image."
            except Exception as exc:
                error = f"Prediction failed: {exc}"

    if CLASSIFICATION_REPORT_PATH.exists():
        classification_report_text = CLASSIFICATION_REPORT_PATH.read_text(encoding="utf-8")

    return render_template(
        "index.html",
        result=result,
        error=error,
        metadata=METADATA,
        device=str(DEVICE),
        confusion_matrix_url=url_for("confusion_matrix_image") if CONFUSION_MATRIX_PATH.exists() else None,
        roc_curve_url=url_for("roc_curve_image") if ROC_CURVE_PATH.exists() else None,
        pr_curve_url=url_for("pr_curve_image") if PR_CURVE_PATH.exists() else None,
        classification_report_text=classification_report_text,
    )


if __name__ == "__main__":
    app.run(debug=True)

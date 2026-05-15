"""
Evaluation script for CG vs PG Classification
Computes comprehensive metrics and generates visualizations
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .config import (
    CLASS_NAMES,
    DATASET_DIR,
    DEVICE,
    MODEL_PATH,
    PLOTS_DIR,
    REPORTS_DIR,
    SEED,
)
from .dataset import make_loaders, set_global_seeds
from .model import build_model, load_model


@torch.no_grad()
def _collect_predictions(model, loader, device):
    """
    Collect predictions and true labels from the model
    
    Args:
        model: Trained PyTorch model
        loader: DataLoader for test data
        device: Device to run inference on
        
    Returns:
        tuple: (true_labels, predicted_probabilities)
    """
    y_true = []
    y_prob = []

    for x, y in loader:
        x = x.to(device)
        logits = model(x).squeeze(1)
        prob_pg = torch.sigmoid(logits).detach().cpu().numpy()
        y_true.append(y.numpy())
        y_prob.append(prob_pg)

    y_true = np.concatenate(y_true, axis=0).astype(np.int32)
    y_prob = np.concatenate(y_prob, axis=0).astype(np.float32)
    return y_true, y_prob


def plot_confusion_matrix(cm, class_names, save_path):
    """
    Plot and save confusion matrix
    
    Args:
        cm: Confusion matrix
        class_names: List of class names
        save_path: Path to save the plot
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={"size": 14},
        cbar_kws={"shrink": 0.8}
    )
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.title("Confusion Matrix (Test Set)", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_roc_curve(y_true, y_prob, save_path):
    """
    Plot and save ROC curve
    
    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        save_path: Path to save the plot
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_score = roc_auc_score(y_true, y_prob)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc_score:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_pr_curve(y_true, y_prob, save_path):
    """
    Plot and save Precision-Recall curve

    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        save_path: Path to save the plot
    """
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap_score = average_precision_score(y_true, y_prob)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, linewidth=2, label=f'PR Curve (AP = {ap_score:.3f})')
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    plt.legend(loc='lower left', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def main() -> None:
    """
    Main evaluation function
    Computes comprehensive metrics and generates visualizations
    """
    print("Starting CG vs PG Classification Evaluation")
    print("=" * 50)
    
    # Setup
    set_global_seeds(SEED)
    device = torch.device(DEVICE)
    print(f"Using device: {device}")
    
    # Load data
    print("Loading test dataset...")
    _, _, test_loader, meta = make_loaders(DATASET_DIR)
    print(f"Test set: {meta['n_test']} samples")
    
    # Load model
    print("Loading trained model...")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Please train first.")
    
    model, loaded_class_names, model_metadata = load_model(MODEL_PATH)
    model.to(device)
    model.eval()
    print(f"Model loaded successfully from {MODEL_PATH}")
    
    # Collect predictions
    print("Running inference on test set...")
    y_true, y_prob = _collect_predictions(model, test_loader, device)
    y_pred = (y_prob >= 0.5).astype(np.int32)
    
    # Compute metrics
    print("Computing metrics...")
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    
    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        zero_division=0,
        digits=4
    )
    
    # Compile metrics
    metrics = {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "auc_roc": float(auc),
        "dataset_split": meta,
        "threshold": 0.5,
        "model_metadata": model_metadata,
        "confusion_matrix": {
            "true_negative": int(cm[0, 0]),
            "false_positive": int(cm[0, 1]),
            "false_negative": int(cm[1, 0]),
            "true_positive": int(cm[1, 1])
        }
    }
    
    # Save results
    print("Saving evaluation results...")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save metrics
    (REPORTS_DIR / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    
    # Save classification report
    (REPORTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")
    
    # Generate plots
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Confusion matrix
    plot_confusion_matrix(
        cm, CLASS_NAMES, PLOTS_DIR / "confusion_matrix_test.png"
    )
    
    # ROC curve
    plot_roc_curve(
        y_true, y_prob, PLOTS_DIR / "roc_curve_test.png"
    )

    # PR curve
    plot_pr_curve(
        y_true, y_prob, PLOTS_DIR / "pr_curve_test.png"
    )
    
    # Print results
    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"Accuracy:     {acc:.4f}")
    print(f"Precision:    {precision:.4f}")
    print(f"Recall:       {recall:.4f}")
    print(f"F1-Score:     {f1:.4f}")
    print(f"AUC-ROC:      {auc:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"True Negatives (CG→CG):  {cm[0, 0]}")
    print(f"False Positives (PG→CG): {cm[0, 1]}")
    print(f"False Negatives (CG→PG): {cm[1, 0]}")
    print(f"True Positives (PG→PG):  {cm[1, 1]}")
    print(f"\nDetailed Classification Report:")
    print(report)
    
    print(f"\nFiles saved:")
    print(f"  Metrics: {REPORTS_DIR / 'test_metrics.json'}")
    print(f"  Report:  {REPORTS_DIR / 'classification_report.txt'}")
    print(f"  Confusion Matrix: {PLOTS_DIR / 'confusion_matrix_test.png'}")
    print(f"  ROC Curve: {PLOTS_DIR / 'roc_curve_test.png'}")
    print(f"  PR Curve: {PLOTS_DIR / 'pr_curve_test.png'}")


if __name__ == "__main__":
    main()

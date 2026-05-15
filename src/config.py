"""
Configuration file for CG vs PG Classification Project
Contains all paths, hyperparameters, and settings
"""

import os
import torch
from pathlib import Path

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / ".torch"))
DATASET_DIR = PROJECT_ROOT / "DATASET-2-CLASS"
MODEL_PATH = PROJECT_ROOT / "models" / "best_cg_vs_pg.pt"
CLASS_NAMES_PATH = PROJECT_ROOT / "models" / "class_names.txt"
REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"
PLOTS_DIR = PROJECT_ROOT / "artifacts" / "plots"

# Create directories if they don't exist
for dir_path in [MODEL_PATH.parent, REPORTS_DIR, PLOTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Dataset paths
CG_DIR = DATASET_DIR / "CG"
PG_DIR = DATASET_DIR / "PG"

# Model parameters
IMG_SIZE = 224  # MobileNetV2 input size
BATCH_SIZE = 32
NUM_CLASSES = 2  # Binary classification
CLASS_NAMES = ["CG", "PG"]

# Training hyperparameters
SEED = 42
EPOCHS = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 5
DROPOUT_RATE = 0.3

# Data split ratios
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Device settings
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Data augmentation settings
TRAIN_TRANSFORMS = {
    "resize": IMG_SIZE,
    "horizontal_flip": 0.5,
    "rotation": 15,
    "brightness": 0.2,
    "contrast": 0.2,
    "saturation": 0.2,
    "normalize_mean": [0.485, 0.456, 0.406],  # ImageNet stats
    "normalize_std": [0.229, 0.224, 0.225]
}

VAL_TEST_TRANSFORMS = {
    "resize": IMG_SIZE,
    "normalize_mean": [0.485, 0.456, 0.406],
    "normalize_std": [0.229, 0.224, 0.225]
}

print(f"Configuration loaded. Using device: {DEVICE}")
print(f"Dataset directory: {DATASET_DIR}")
print(f"Model will be saved to: {MODEL_PATH}")

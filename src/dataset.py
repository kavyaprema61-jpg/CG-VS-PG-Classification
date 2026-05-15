from __future__ import annotations

import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import BATCH_SIZE, IMG_SIZE, SEED, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, TRAIN_TRANSFORMS, VAL_TEST_TRANSFORMS


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def _collect_paths_and_labels(dataset_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    cg_dir = dataset_dir / "CG"
    pg_dir = dataset_dir / "PG"

    if not cg_dir.is_dir() or not pg_dir.is_dir():
        raise FileNotFoundError(
            f"Expected folders 'CG' and 'PG' under {dataset_dir}"
        )

    cg_paths = [p for p in cg_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    pg_paths = [p for p in pg_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]

    if not cg_paths or not pg_paths:
        raise ValueError(
            "No image files found. Check extensions and folder structure."
        )

    paths = np.array([str(p) for p in cg_paths + pg_paths], dtype=object)
    labels = np.array([0] * len(cg_paths) + [1] * len(pg_paths), dtype=np.int64)
    return paths, labels


class ImageBinaryDataset(Dataset):
    def __init__(self, paths: np.ndarray, labels: np.ndarray, transform) -> None:
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        label = int(self.labels[idx])
        image = Image.open(path).convert("RGB")
        tensor = self.transform(image)
        target = torch.tensor(label, dtype=torch.float32)
        return tensor, target


def _make_transforms():
    # Training transforms with data augmentation
    train_tf = transforms.Compose([
        transforms.Resize((TRAIN_TRANSFORMS["resize"], TRAIN_TRANSFORMS["resize"])),
        transforms.RandomHorizontalFlip(p=TRAIN_TRANSFORMS["horizontal_flip"]),
        transforms.RandomRotation(TRAIN_TRANSFORMS["rotation"]),
        transforms.ColorJitter(
            brightness=TRAIN_TRANSFORMS["brightness"],
            contrast=TRAIN_TRANSFORMS["contrast"],
            saturation=TRAIN_TRANSFORMS["saturation"]
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=TRAIN_TRANSFORMS["normalize_mean"],
            std=TRAIN_TRANSFORMS["normalize_std"]
        ),
    ])

    # Validation/Test transforms (no augmentation)
    eval_tf = transforms.Compose([
        transforms.Resize((VAL_TEST_TRANSFORMS["resize"], VAL_TEST_TRANSFORMS["resize"])),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=VAL_TEST_TRANSFORMS["normalize_mean"],
            std=VAL_TEST_TRANSFORMS["normalize_std"]
        ),
    ])
    return train_tf, eval_tf


def make_loaders(dataset_dir: Path) -> Tuple[DataLoader, DataLoader, DataLoader, dict]:
    paths, labels = _collect_paths_and_labels(dataset_dir)

    # Stratified split using configured ratios
    X_train, X_temp, y_train, y_temp = train_test_split(
        paths,
        labels,
        test_size=VAL_RATIO + TEST_RATIO,
        stratify=labels,
        random_state=SEED,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        stratify=y_temp,
        random_state=SEED,
    )

    meta = {
        "n_total": int(len(paths)),
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "class_counts_total": {
            "CG": int(np.sum(labels == 0)),
            "PG": int(np.sum(labels == 1)),
        },
    }

    train_tf, eval_tf = _make_transforms()

    train_ds = ImageBinaryDataset(X_train, y_train, train_tf)
    val_ds = ImageBinaryDataset(X_val, y_val, eval_tf)
    test_ds = ImageBinaryDataset(X_test, y_test, eval_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    return train_loader, val_loader, test_loader, meta


def set_global_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

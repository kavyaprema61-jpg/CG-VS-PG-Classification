"""
Training script for CG vs PG Classification
Implements transfer learning with MobileNetV2, early stopping, and comprehensive logging
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from .config import (
    CLASS_NAMES,
    CLASS_NAMES_PATH,
    DATASET_DIR,
    DEVICE,
    EPOCHS,
    LEARNING_RATE,
    MODEL_PATH,
    PLOTS_DIR,
    REPORTS_DIR,
    SEED,
    WEIGHT_DECAY,
    EARLY_STOPPING_PATIENCE,
)
from .dataset import make_loaders, set_global_seeds
from .model import build_model, save_model, count_parameters


def _accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    probs = torch.sigmoid(logits).squeeze(1)
    preds = (probs >= 0.5).to(dtype=y.dtype)
    return float((preds == y).float().mean().item())


def _run_epoch(model, loader, criterion, device, optimizer=None):
    """
    Run one epoch of training or validation
    
    Args:
        model: PyTorch model
        loader: DataLoader
        criterion: Loss function
        device: Device to run on
        optimizer: Optimizer (None for validation)
        
    Returns:
        tuple: (average_loss, average_accuracy)
    """
    is_train = optimizer is not None
    model.train(is_train)

    losses = []
    accs = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device).unsqueeze(1)

        logits = model(x)
        loss = criterion(logits, y)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        losses.append(float(loss.detach().cpu()))
        accs.append(_accuracy_from_logits(logits.detach(), y.squeeze(1)))

    return float(np.mean(losses)), float(np.mean(accs))


def plot_history(history: dict, out_path: Path) -> None:
    """
    Plot training history and save to file
    
    Args:
        history: Dictionary with training metrics
        out_path: Path to save the plot
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], label="train_loss", linewidth=2)
    plt.plot(epochs, history["val_loss"], label="val_loss", linewidth=2)
    plt.title("Training and Validation Loss", fontsize=14)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], label="train_acc", linewidth=2)
    plt.plot(epochs, history["val_acc"], label="val_acc", linewidth=2)
    plt.title("Training and Validation Accuracy", fontsize=14)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def main() -> None:
    """
    Main training function
    Implements transfer learning with early stopping and comprehensive logging
    """
    print("Starting CG vs PG Classification Training")
    print("=" * 50)
    
    # Set seeds for reproducibility
    set_global_seeds(SEED)
    
    # Setup device
    device = torch.device(DEVICE)
    print(f"Using device: {device}")
    
    # Load data
    print("Loading dataset...")
    train_loader, val_loader, _, meta = make_loaders(DATASET_DIR)
    print(f"Dataset loaded: {meta}")
    
    # Build model
    print("Building model...")
    model = build_model(freeze_backbone=True).to(device)
    trainable_params, total_params = count_parameters(model)
    print(f"Model parameters: {trainable_params:,} trainable / {total_params:,} total")
    
    # Setup training components
    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    
    # Save class names
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    CLASS_NAMES_PATH.write_text("\n".join(CLASS_NAMES), encoding="utf-8")
    
    # Training history
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "learning_rates": []
    }
    
    # Early stopping setup
    best_val_loss = float("inf")
    patience_counter = 0
    best_epoch = 0
    
    print(f"\nTraining for {EPOCHS} epochs with early stopping (patience={EARLY_STOPPING_PATIENCE})")
    print("-" * 50)
    
    start_time = time.time()
    
    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()
        
        # Training and validation
        train_loss, train_acc = _run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer
        )
        val_loss, val_acc = _run_epoch(
            model, val_loader, criterion, device, optimizer=None
        )
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Print learning rate change
        if hasattr(scheduler, 'last_epoch') and len(history["learning_rates"]) > 0:
            if current_lr != history["learning_rates"][-1]:
                print(f"  ↳ Learning rate reduced to {current_lr:.6f}")
        
        # Update history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["learning_rates"].append(current_lr)
        
        epoch_time = time.time() - epoch_start
        
        # Print progress
        print(
            f"Epoch {epoch:03d}/{EPOCHS} ({epoch_time:.1f}s) | "
            f"Train: {train_loss:.4f} loss, {train_acc:.4f} acc | "
            f"Val: {val_loss:.4f} loss, {val_acc:.4f} acc | "
            f"LR: {current_lr:.6f}"
        )
        
        # Early stopping and model saving
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            
            # Save best model
            model_metadata = {
                "epoch": epoch,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "trainable_params": trainable_params,
                "total_params": total_params,
                "dataset_info": meta
            }
            
            save_model(model, MODEL_PATH, CLASS_NAMES, model_metadata)
            print(f"  ↳ New best model saved! (val_loss: {best_val_loss:.6f})")
        else:
            patience_counter += 1
            
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"\nEarly stopping triggered at epoch {epoch}")
            print(f"Best epoch: {best_epoch} (val_loss: {best_val_loss:.6f})")
            break
    
    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time:.1f} seconds")
    print(f"Best validation loss: {best_val_loss:.6f} (epoch {best_epoch})")
    
    # Save training artifacts
    print("\nSaving training artifacts...")
    
    # Dataset split info
    (REPORTS_DIR / "dataset_split.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    
    # Training history
    (REPORTS_DIR / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    
    # Training curves
    plot_history(history, PLOTS_DIR / "train_val_curves.png")
    
    print("Training artifacts saved successfully!")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Plots saved to: {PLOTS_DIR}")
    print(f"Reports saved to: {REPORTS_DIR}")


if __name__ == "__main__":
    main()

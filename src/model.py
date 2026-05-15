"""
Model architecture for CG vs PG Classification
Uses MobileNetV2 with transfer learning for binary classification
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from .config import DROPOUT_RATE, NUM_CLASSES


def build_model(freeze_backbone: bool = True, pretrained: bool = True) -> nn.Module:
    """
    Build MobileNetV2 model for binary classification
    
    Args:
        freeze_backbone: Whether to freeze the pretrained backbone
        pretrained: Whether to initialize the backbone with ImageNet weights
        
    Returns:
        nn.Module: Configured model for CG vs PG classification
    """
    # Load pretrained MobileNetV2
    weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v2(weights=weights)

    # Freeze backbone parameters if specified
    if freeze_backbone:
        for p in model.features.parameters():
            p.requires_grad = False

    # Replace classifier with custom binary classification head
    model.classifier = nn.Sequential(
        nn.Dropout(p=DROPOUT_RATE),
        nn.Linear(model.last_channel, NUM_CLASSES if NUM_CLASSES > 2 else 1),
    )
    
    return model


@torch.no_grad()
def predict_proba_pg(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
    Predict probability of image being PG (class 1)
    
    Args:
        model: Trained model
        x: Input tensor
        
    Returns:
        torch.Tensor: Probability of PG class
    """
    model.eval()
    logits = model(x)
    return torch.sigmoid(logits).squeeze(1)


@torch.no_grad()
def predict_batch(model: nn.Module, dataloader, device: str = "cpu"):
    """
    Get predictions for entire dataset
    
    Args:
        model: Trained model
        dataloader: DataLoader with data
        device: Device to run inference on
        
    Returns:
        tuple: (predictions, true_labels, probabilities)
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    for inputs, labels in dataloader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        # Get predictions
        with torch.no_grad():
            logits = model(inputs)
            probs = torch.sigmoid(logits).squeeze(1)
            preds = (probs >= 0.5).float()
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
    
    return torch.tensor(all_preds), torch.tensor(all_labels), torch.tensor(all_probs)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """
    Count trainable and total parameters in model
    
    Args:
        model: PyTorch model
        
    Returns:
        tuple: (trainable_params, total_params)
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def save_model(model: nn.Module, path: str, class_names: list, metadata: dict = None):
    """
    Save model with metadata
    
    Args:
        model: Trained model
        path: Path to save model
        class_names: List of class names
        metadata: Additional metadata to save
    """
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': class_names,
        'metadata': metadata or {}
    }, path)


def load_model(path: str, model_class=None):
    """
    Load model from checkpoint
    
    Args:
        path: Path to saved model
        model_class: Model class to instantiate (if None, builds MobileNetV2)
        
    Returns:
        tuple: (model, class_names, metadata)
    """
    checkpoint = torch.load(path, map_location='cpu')
    
    if model_class is None:
        model = build_model(pretrained=False)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    class_names = checkpoint['class_names']
    metadata = checkpoint.get('metadata', {})
    
    return model, class_names, metadata

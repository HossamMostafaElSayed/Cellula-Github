from typing import List

import torch
from torch import nn
import torchvision.models as models


def create_model(model_arch: str = "resnet50", num_classes: int = 7, freeze_backbone: bool = False) -> nn.Module:
    """Factory function to create model based on architecture selection.
    
    Args:
        model_arch: Model architecture ('custom', 'resnet50', 'efficientnet')
        num_classes: Number of output classes
        freeze_backbone: Whether to freeze backbone weights for transfer learning
    
    Returns:
        PyTorch model instance
    """
    if model_arch == "resnet50":
        return TeethResNet50(num_classes=num_classes, freeze_backbone=freeze_backbone)
    elif model_arch == "efficientnet":
        return TeethEfficientNet(num_classes=num_classes, freeze_backbone=freeze_backbone)
    elif model_arch == "custom":
        return TeethCNN(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model architecture: {model_arch}")


class TeethCNN(nn.Module):
    """Original custom CNN architecture with 4 convolutional blocks."""
    def __init__(self, num_classes: int = 7) -> None:
        super().__init__()
        self.features = nn.Sequential(
            self._conv_block(3, 32),
            self._conv_block(32, 64),
            self._conv_block(64, 128),
            self._conv_block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4), #  turns off 40% of neuron To stop the model from memorizing the answers (overfitting)
            nn.Linear(128, num_classes),
        )

    @staticmethod
    def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


class TeethResNet50(nn.Module):
    """Pre-trained ResNet50 model for teeth classification with transfer learning."""
    def __init__(self, num_classes: int = 7, freeze_backbone: bool = False) -> None:
        super().__init__()
        # Load pre-trained ResNet50
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        
        # Freeze backbone weights if specified (useful for low-data regimes)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Replace the final classification layer
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class TeethEfficientNet(nn.Module):
    """Pre-trained EfficientNet-B2 model for teeth classification."""
    def __init__(self, num_classes: int = 7, freeze_backbone: bool = False) -> None:
        super().__init__()
        # Load pre-trained EfficientNet-B2
        self.backbone = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.IMAGENET1K_V1)
        
        # Freeze backbone weights if specified
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Replace the final classification layer
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(num_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

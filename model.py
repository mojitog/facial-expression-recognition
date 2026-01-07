import torch
import torch.nn as nn
from torchvision import models

def create_model(num_classes: int, freeze_backbone: bool = True) -> nn.Module:
    """
    Create a ResNet18 model for image classification.

    Args:
        num_classes (int): Number of output classes.
        freeze_backbone (bool): If True, freeze the backbone layers.

    Returns:
        nn.Module: The modified ResNet18 model.
    """
    model = models.resnet18(pretrained=True)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace the final fully connected layer
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model


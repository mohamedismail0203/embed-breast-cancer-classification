"""Image backbones (ResNet-50, EfficientNetV2-S, ConvNeXt-Tiny) from timm."""
from __future__ import annotations

import timm
import torch.nn as nn


def build_model(backbone: str, n_classes: int, pretrained: bool = True) -> nn.Module:
    return timm.create_model(backbone, pretrained=pretrained, num_classes=n_classes)


def gradcam_layer(model: nn.Module, backbone: str) -> nn.Module:
    """Last convolutional stage, used as the Grad-CAM target layer."""
    if backbone.startswith("resnet"):
        return model.layer4
    if "efficientnet" in backbone:
        return model.conv_head
    if backbone.startswith("convnext"):
        return model.stages[-1]
    raise ValueError(f"no Grad-CAM layer known for {backbone}")

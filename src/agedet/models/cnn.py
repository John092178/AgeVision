"""CNN backbones (ResNet50, ResNet18, EfficientNet-B0) with regression or DEX heads."""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from agedet.utils.config import resolve_path


def _ensure_torch_home() -> None:
    """Default TORCH_HOME to the project's gitignored checkpoint cache if unset."""
    os.environ.setdefault("TORCH_HOME", str(resolve_path("experiments/checkpoints/torch_cache")))


def _build_backbone(name: str, pretrained: bool) -> tuple[nn.Module, int, nn.Module]:
    """Instantiate torchvision backbone, return ``(feature_extractor, feat_dim, gradcam_layer)``."""
    _ensure_torch_home()
    key = name.lower()
    if key == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        net = models.resnet50(weights=weights)
        feat_dim = net.fc.in_features
        net.fc = nn.Identity()
        target_layer = net.layer4[-1]
        return net, feat_dim, target_layer

    if key == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=weights)
        feat_dim = net.fc.in_features
        net.fc = nn.Identity()
        target_layer = net.layer4[-1]
        return net, feat_dim, target_layer

    if key == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        net = models.efficientnet_b0(weights=weights)
        feat_dim = net.classifier[1].in_features
        net.classifier = nn.Identity()
        target_layer = net.features[-1]
        return net, feat_dim, target_layer

    raise ValueError(f"Unsupported backbone '{name}'. Choose from: resnet50, resnet18, efficientnet_b0")


class AgeEstimatorCNN(nn.Module):
    """Configurable CNN for direct age regression or DEX expected-value classification."""

    def __init__(
        self,
        backbone: str = "resnet50",
        pretrained: bool = True,
        head_type: str = "regression",
        num_classes: int = 101,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone.lower()
        self.head_type = head_type.lower()
        self.num_classes = int(num_classes)

        if self.head_type not in {"regression", "dex"}:
            raise ValueError(f"Unsupported head_type: {head_type}")

        self.backbone, feat_dim, self._gradcam_layer = _build_backbone(
            self.backbone_name, pretrained=pretrained
        )

        out_dim = 1 if self.head_type == "regression" else self.num_classes
        self.head = nn.Sequential(
            nn.Dropout(p=float(dropout)),
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=float(dropout)),
            nn.Linear(256, out_dim),
        )
        self.register_buffer(
            "age_values",
            torch.arange(self.num_classes, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw regression scalar ``(B, 1)`` or DEX logits ``(B, num_classes)``."""
        features = self.backbone(x)
        return self.head(features)

    def output_to_age(self, output: torch.Tensor) -> torch.Tensor:
        """Convert model output tensor to predicted age in years ``(B,)``."""
        if self.head_type == "regression":
            return output.view(-1)
        probs = F.softmax(output, dim=-1)
        ages = self.age_values.to(device=output.device, dtype=probs.dtype)
        return torch.sum(probs * ages, dim=-1)

    @torch.no_grad()
    def predict_age(self, x: torch.Tensor) -> torch.Tensor:
        """Predict age in years for a batch of images ``(B, C, H, W)``."""
        output = self.forward(x)
        return self.output_to_age(output)

    def freeze_backbone(self) -> None:
        """Freeze backbone parameters so only the custom head trains."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze all backbone parameters for end-to-end fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def get_target_layer(self) -> nn.Module:
        """Return the final convolutional block used for Grad-CAM."""
        return self._gradcam_layer


def build_model(config: dict[str, Any]) -> AgeEstimatorCNN:
    """Instantiate ``AgeEstimatorCNN`` from YAML config."""
    m_cfg = config["model"]
    return AgeEstimatorCNN(
        backbone=str(m_cfg.get("backbone", "resnet50")),
        pretrained=bool(m_cfg.get("pretrained", True)),
        head_type=str(m_cfg.get("head_type", "regression")),
        num_classes=int(m_cfg.get("num_classes", 101)),
        dropout=float(m_cfg.get("dropout", 0.2)),
    )

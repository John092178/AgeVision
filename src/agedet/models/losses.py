"""Loss functions for regression and DEX age estimation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class DEXLoss(nn.Module):
    """Combined Cross-Entropy + L1 expected-age loss for DEX (0..100) classification."""

    def __init__(
        self,
        num_classes: int = 101,
        ce_weight: float = 1.0,
        l1_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.ce_weight = float(ce_weight)
        self.l1_weight = float(l1_weight)
        self.register_buffer(
            "age_values",
            torch.arange(self.num_classes, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, logits: torch.Tensor, target_age: torch.Tensor) -> torch.Tensor:
        """Compute ``ce_weight * CE(logits, class) + l1_weight * L1(E[age], target_age)``."""
        target_age = target_age.float().view(-1)
        target_cls = torch.clamp(target_age.round().long(), min=0, max=self.num_classes - 1)

        ce_loss = F.cross_entropy(logits, target_cls)

        probs = F.softmax(logits, dim=-1)
        ages = self.age_values.to(device=logits.device, dtype=probs.dtype)
        expected_age = torch.sum(probs * ages, dim=-1)
        l1_loss = F.l1_loss(expected_age, target_age)

        return self.ce_weight * ce_loss + self.l1_weight * l1_loss


class RegressionLoss(nn.Module):
    """Wrapper around L1 or Huber loss handling shape alignment."""

    def __init__(self, loss_type: str = "l1", huber_delta: float = 1.0) -> None:
        super().__init__()
        kind = loss_type.lower()
        if kind == "l1":
            self.criterion: nn.Module = nn.L1Loss()
        elif kind in {"huber", "smooth_l1"}:
            self.criterion = nn.HuberLoss(delta=float(huber_delta))
        else:
            raise ValueError(f"Unsupported regression loss type: {loss_type}")

    def forward(self, preds: torch.Tensor, target_age: torch.Tensor) -> torch.Tensor:
        return self.criterion(preds.view(-1), target_age.float().view(-1))


def build_loss(config: dict[str, Any]) -> nn.Module:
    """Build loss module from experiment config."""
    model_cfg = config["model"]
    train_cfg = config["training"]
    head_type = str(model_cfg.get("head_type", "regression")).lower()

    if head_type == "dex":
        return DEXLoss(
            num_classes=int(model_cfg.get("num_classes", 101)),
            ce_weight=float(train_cfg.get("ce_weight", 1.0)),
            l1_weight=float(train_cfg.get("l1_weight", 1.0)),
        )
    if head_type == "regression":
        return RegressionLoss(
            loss_type=str(train_cfg.get("loss", "l1")),
            huber_delta=float(train_cfg.get("huber_delta", 1.0)),
        )
    raise ValueError(f"Unsupported head_type: {head_type}")

"""Unit tests for regression and DEX loss functions."""

from __future__ import annotations

import math

import pytest
import torch

from agedet.models.losses import DEXLoss, RegressionLoss, build_loss


def test_dex_loss_uniform_logits() -> None:
    loss_fn = DEXLoss(num_classes=101)
    logits = torch.zeros(2, 101)
    target = torch.tensor([50.0, 50.0])

    loss = loss_fn(logits, target)
    assert loss.item() == pytest.approx(math.log(101), rel=1e-5)


def test_dex_loss_prefers_correct_class() -> None:
    loss_fn = DEXLoss(num_classes=101)
    target = torch.tensor([30.0])

    good = torch.full((1, 101), -20.0)
    good[0, 30] = 20.0
    bad = torch.full((1, 101), -20.0)
    bad[0, 80] = 20.0

    assert loss_fn(good, target).item() < loss_fn(bad, target).item()
    assert loss_fn(good, target).item() == pytest.approx(0.0, abs=1e-3)


def test_dex_loss_clamps_out_of_range_targets() -> None:
    loss_fn = DEXLoss(num_classes=101)
    logits = torch.zeros(1, 101)
    assert torch.isfinite(loss_fn(logits, torch.tensor([150.0])))


def test_regression_loss_shapes_and_values() -> None:
    l1 = RegressionLoss("l1")
    preds = torch.tensor([[1.0], [2.0]])
    targets = torch.tensor([2.0, 4.0])
    assert l1(preds, targets).item() == pytest.approx(1.5)

    huber = RegressionLoss("huber", huber_delta=1.0)
    assert huber(preds, targets).item() > 0
    with pytest.raises(ValueError):
        RegressionLoss("quantile")


def test_build_loss_from_config() -> None:
    regression = build_loss(
        {
            "model": {"head_type": "regression"},
            "training": {"loss": "huber", "huber_delta": 2.0},
        }
    )
    assert isinstance(regression, RegressionLoss)

    dex = build_loss(
        {
            "model": {"head_type": "dex", "num_classes": 101},
            "training": {"ce_weight": 1.0, "l1_weight": 0.5},
        }
    )
    assert isinstance(dex, DEXLoss)
    assert dex.l1_weight == 0.5

    with pytest.raises(ValueError):
        build_loss({"model": {"head_type": "ordinal"}, "training": {}})

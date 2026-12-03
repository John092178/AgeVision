"""Unit tests for CNN model heads and age conversion (CPU only)."""

from __future__ import annotations

import pytest
import torch

from agedet.models.cnn import AgeEstimatorCNN


@pytest.fixture(scope="module")
def regression_model() -> AgeEstimatorCNN:
    model = AgeEstimatorCNN(backbone="resnet18", pretrained=False, head_type="regression")
    return model.eval()


@pytest.fixture(scope="module")
def dex_model() -> AgeEstimatorCNN:
    model = AgeEstimatorCNN(backbone="resnet18", pretrained=False, head_type="dex")
    return model.eval()


def test_regression_forward_and_age(regression_model: AgeEstimatorCNN) -> None:
    with torch.no_grad():
        output = regression_model(torch.zeros(2, 3, 64, 64))
        ages = regression_model.predict_age(torch.zeros(2, 3, 64, 64))
    assert output.shape == (2, 1)
    assert ages.shape == (2,)


def test_dex_forward_and_expected_age(dex_model: AgeEstimatorCNN) -> None:
    with torch.no_grad():
        logits = dex_model(torch.zeros(2, 3, 64, 64))
        ages = dex_model.output_to_age(logits)
    assert logits.shape == (2, 101)
    assert ages.shape == (2,)
    assert torch.all(ages >= 0) and torch.all(ages <= 100)


def test_freeze_and_unfreeze_backbone(regression_model: AgeEstimatorCNN) -> None:
    regression_model.freeze_backbone()
    assert all(not p.requires_grad for p in regression_model.backbone.parameters())
    assert all(p.requires_grad for p in regression_model.head.parameters())

    regression_model.unfreeze_backbone()
    assert all(p.requires_grad for p in regression_model.backbone.parameters())


def test_gradcam_target_layer_is_module(regression_model: AgeEstimatorCNN) -> None:
    assert isinstance(regression_model.get_target_layer(), torch.nn.Module)


def test_invalid_backbone_and_head() -> None:
    with pytest.raises(ValueError):
        AgeEstimatorCNN(backbone="vgg16", pretrained=False)
    with pytest.raises(ValueError):
        AgeEstimatorCNN(backbone="resnet18", pretrained=False, head_type="ordinal")

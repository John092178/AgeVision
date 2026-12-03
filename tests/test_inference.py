"""Unit tests for inference helpers (no model checkpoint required)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from agedet.inference.engine import AgePredictor, FacePrediction, _resolve_device, draw_predictions


def test_resolve_device_cpu() -> None:
    assert _resolve_device("cpu") == torch.device("cpu")
    assert _resolve_device("CPU") == torch.device("cpu")
    assert _resolve_device("auto").type in {"cpu", "cuda"}


def test_face_prediction_geometry() -> None:
    pred = FacePrediction(box=(10, 10, 40, 50), confidence=0.8, age=30.0)
    assert pred.width == 30
    assert pred.height == 40
    assert pred.area == 1200


def test_crop_with_margin_clips_to_image() -> None:
    predictor = object.__new__(AgePredictor)
    predictor.crop_margin = 0.2
    image = np.arange(100 * 100 * 3, dtype=np.uint8).reshape(100, 100, 3)

    crop = predictor._crop_with_margin(image, (10, 10, 30, 30))
    assert crop.shape == (28, 28, 3)  # 20 px box + 4 px margin per side

    edge = predictor._crop_with_margin(image, (0, 0, 20, 20))
    assert edge.shape == (24, 24, 3)


def test_draw_predictions_draws_box_and_label() -> None:
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    predictions = [FacePrediction(box=(30, 20, 70, 70), confidence=0.75, age=42.3)]
    output = draw_predictions(image, predictions)

    assert output.shape == image.shape
    assert output is not image
    assert output.sum() > 0
    # Original frame is untouched.
    assert image.sum() == 0


def test_draw_predictions_handles_label_at_top_edge() -> None:
    image = np.zeros((60, 60, 3), dtype=np.uint8)
    predictions = [FacePrediction(box=(50, 0, 60, 50), confidence=0.4, age=7.0)]
    output = draw_predictions(image, predictions)
    assert output.shape == image.shape
    assert output.sum() > 0

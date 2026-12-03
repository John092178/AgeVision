"""Unit tests for face detection module."""

from __future__ import annotations

import numpy as np

from agedet.detection.face_detector import FaceDetection, FaceDetector, _to_bgr


def _detector() -> FaceDetector:
    # Avoid MediaPipe/ONNX initialization and network access.
    return FaceDetector(
        config={},
        backend="opencv_dnn",
        fallback_on_empty=False,
        auto_download=False,
    )


def test_face_detection_geometry() -> None:
    det = FaceDetection(box=(10, 20, 40, 60), confidence=0.9)
    assert det.width == 30
    assert det.height == 40
    assert det.area == 1200
    assert FaceDetection(box=(10, 10, 5, 5), confidence=0.1).area == 0


def test_to_bgr_conversions() -> None:
    gray = np.zeros((4, 4), dtype=np.uint8)
    assert _to_bgr(gray).shape == (4, 4, 3)

    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    rgb[..., 0] = 255  # red in RGB
    bgr = _to_bgr(rgb, color_format="rgb")
    assert bgr is not None
    assert bgr[0, 0, 2] == 255

    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    assert _to_bgr(rgba, color_format="rgb").shape == (4, 4, 3)
    assert _to_bgr(np.zeros((0, 0, 3), dtype=np.uint8)) is None
    assert _to_bgr(np.zeros((4, 4, 5), dtype=np.uint8)) is None


def test_filter_and_clip_applies_thresholds_and_clipping() -> None:
    det = _detector()
    det.min_confidence = 0.5
    det.min_face_size = 10
    raw = [
        (-5, -5, 50, 50, 0.9, "mediapipe"),  # clipped, kept
        (10, 10, 15, 15, 0.9, "mediapipe"),  # too small
        (20, 20, 60, 60, 0.2, "mediapipe"),  # low confidence
        (70, 70, 120, 120, 0.8, "mediapipe"),  # clipped to image bounds
    ]
    filtered = det._filter_and_clip(raw, img_w=100, img_h=100)
    assert [d.box for d in filtered] == [(0, 0, 50, 50), (70, 70, 100, 100)]
    assert all(0 <= d.confidence <= 1 for d in filtered)
    # Sorted by confidence descending.
    assert filtered[0].confidence >= filtered[1].confidence


def test_detect_returns_empty_for_tiny_or_invalid_images() -> None:
    det = _detector()
    det.min_face_size = 20
    assert det.detect(np.zeros((5, 5, 3), dtype=np.uint8)) == []
    assert det.detect(np.zeros((0, 0, 3), dtype=np.uint8)) == []

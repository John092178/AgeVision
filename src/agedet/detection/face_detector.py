"""Face detection wrapper using MediaPipe with OpenCV DNN (YuNet ONNX) fallback."""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from agedet.utils.config import load_config, resolve_path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FaceDetection:
    """Detected face bounding box in pixel coordinates and confidence score."""

    box: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    backend: str = "mediapipe"

    @property
    def width(self) -> int:
        return max(0, self.box[2] - self.box[0])

    @property
    def height(self) -> int:
        return max(0, self.box[3] - self.box[1])

    @property
    def area(self) -> int:
        return self.width * self.height


def _ensure_file(path: Path, url: str | None) -> bool:
    """Ensure ``path`` exists on disk, downloading from ``url`` if provided."""
    if path.is_file() and path.stat().st_size > 0:
        return True
    if not url:
        return False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading detector asset %s -> %s", url, path)
        urllib.request.urlretrieve(url, str(path))
        return path.is_file() and path.stat().st_size > 0
    except Exception as exc:  # pragma: no cover - network dependent
        logger.warning("Failed to download detector asset from %s: %s", url, exc)
        return False


def _to_bgr(image: np.ndarray, color_format: str = "bgr") -> np.ndarray | None:
    """Convert grayscale, RGB, or BGRA images into 3-channel uint8 BGR."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return None

    arr = image
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        code = cv2.COLOR_RGBA2BGR if color_format.lower() == "rgb" else cv2.COLOR_BGRA2BGR
        return cv2.cvtColor(arr, code)
    if arr.ndim == 3 and arr.shape[2] == 3:
        if color_format.lower() == "rgb":
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        return arr
    return None


class FaceDetector:
    """Face detector using MediaPipe Tasks with OpenCV DNN (YuNet) fallback."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        min_confidence: float | None = None,
        min_face_size: int | None = None,
        backend: str | None = None,
        fallback_on_empty: bool = True,
        auto_download: bool = True,
    ) -> None:
        cfg = config if config is not None else load_config("configs/data.yaml")
        det_cfg = cfg.get("detector", {})

        self.min_confidence = float(
            min_confidence if min_confidence is not None else det_cfg.get("min_confidence", 0.5)
        )
        self.min_face_size = int(
            min_face_size if min_face_size is not None else det_cfg.get("min_face_size", 20)
        )
        self.backend = (backend or det_cfg.get("backend", "mediapipe")).lower()
        self.fallback_on_empty = fallback_on_empty

        self._mp_model_path = resolve_path(
            det_cfg.get(
                "mediapipe_model_path",
                "experiments/checkpoints/detector/blaze_face_short_range.tflite",
            )
        )
        self._mp_model_url = det_cfg.get("mediapipe_model_url")
        self._dnn_onnx_path = resolve_path(
            det_cfg.get(
                "dnn_onnx_path",
                "experiments/checkpoints/detector/face_detection_yunet_2023mar.onnx",
            )
        )
        self._dnn_onnx_url = det_cfg.get("dnn_onnx_url")

        self._mp_detector: Any = None
        self._mp_module: Any = None
        self._dnn_detector: Any = None

        if self.backend in {"mediapipe", "auto"}:
            self._init_mediapipe(auto_download=auto_download)
        if self.backend in {"opencv_dnn", "dnn", "auto"} or self.fallback_on_empty:
            self._init_opencv_dnn(auto_download=auto_download)

    def _init_mediapipe(self, auto_download: bool) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python import vision
        except Exception as exc:
            logger.warning("MediaPipe import failed; will use OpenCV DNN fallback: %s", exc)
            return

        if not self._mp_model_path.is_file():
            if not auto_download or not _ensure_file(self._mp_model_path, self._mp_model_url):
                logger.warning("MediaPipe model not found at %s", self._mp_model_path)
                return

        try:
            options = vision.FaceDetectorOptions(
                base_options=BaseOptions(model_asset_path=str(self._mp_model_path)),
                running_mode=vision.RunningMode.IMAGE,
                min_detection_confidence=self.min_confidence,
            )
            self._mp_detector = vision.FaceDetector.create_from_options(options)
            self._mp_module = mp
        except Exception as exc:
            logger.warning("Failed to initialize MediaPipe FaceDetector: %s", exc)
            self._mp_detector = None

    def _init_opencv_dnn(self, auto_download: bool) -> None:
        has_onnx = self._dnn_onnx_path.is_file() or (
            auto_download and _ensure_file(self._dnn_onnx_path, self._dnn_onnx_url)
        )
        if not has_onnx:
            logger.warning("OpenCV DNN ONNX model missing (%s)", self._dnn_onnx_path)
            return

        try:
            self._dnn_detector = cv2.FaceDetectorYN.create(
                model=str(self._dnn_onnx_path),
                config="",
                input_size=(320, 320),
                score_threshold=self.min_confidence,
                nms_threshold=0.3,
                top_k=5000,
            )
        except Exception as exc:
            logger.warning("Failed to initialize OpenCV DNN FaceDetectorYN: %s", exc)
            self._dnn_detector = None

    def _filter_and_clip(
        self,
        raw_boxes: list[tuple[int, int, int, int, float, str]],
        img_w: int,
        img_h: int,
    ) -> list[FaceDetection]:
        detections: list[FaceDetection] = []
        for x1, y1, x2, y2, conf, backend in raw_boxes:
            cx1 = max(0, min(img_w - 1, int(x1)))
            cy1 = max(0, min(img_h - 1, int(y1)))
            cx2 = max(0, min(img_w, int(x2)))
            cy2 = max(0, min(img_h, int(y2)))
            if cx2 - cx1 < self.min_face_size or cy2 - cy1 < self.min_face_size:
                continue
            if conf < self.min_confidence:
                continue
            detections.append(
                FaceDetection(box=(cx1, cy1, cx2, cy2), confidence=float(conf), backend=backend)
            )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def _detect_mediapipe(self, bgr_image: np.ndarray) -> list[FaceDetection]:
        if self._mp_detector is None:
            return []

        h, w = bgr_image.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB))
        mp_image = self._mp_module.Image(
            image_format=self._mp_module.ImageFormat.SRGB,
            data=rgb,
        )
        result = self._mp_detector.detect(mp_image)
        raw: list[tuple[int, int, int, int, float, str]] = []
        for det in result.detections or []:
            bbox = det.bounding_box
            score = float(det.categories[0].score) if det.categories else 0.0
            raw.append(
                (
                    bbox.origin_x,
                    bbox.origin_y,
                    bbox.origin_x + bbox.width,
                    bbox.origin_y + bbox.height,
                    score,
                    "mediapipe",
                )
            )
        return self._filter_and_clip(raw, w, h)

    def _detect_opencv_dnn(self, bgr_image: np.ndarray) -> list[FaceDetection]:
        if self._dnn_detector is None:
            return []

        h, w = bgr_image.shape[:2]
        self._dnn_detector.setInputSize((w, h))
        _, faces = self._dnn_detector.detect(bgr_image)
        if faces is None or len(faces) == 0:
            return []

        raw: list[tuple[int, int, int, int, float, str]] = []
        for face in faces:
            x, y, bw, bh = face[:4]
            conf = float(face[-1])
            raw.append((int(round(x)), int(round(y)), int(round(x + bw)), int(round(y + bh)), conf, "opencv_dnn"))
        return self._filter_and_clip(raw, w, h)

    def detect(self, image: np.ndarray, color_format: str = "bgr") -> list[FaceDetection]:
        """Detect faces in an image and return detections sorted by confidence."""
        bgr = _to_bgr(image, color_format=color_format)
        if bgr is None:
            return []

        h, w = bgr.shape[:2]
        if h < self.min_face_size or w < self.min_face_size:
            return []

        if self.backend in {"opencv_dnn", "dnn"}:
            return self._detect_opencv_dnn(bgr)

        if self._mp_detector is not None:
            try:
                mp_results = self._detect_mediapipe(bgr)
                if mp_results or not self.fallback_on_empty:
                    return mp_results
            except Exception as exc:
                logger.warning("MediaPipe detection failed, falling back to OpenCV DNN: %s", exc)

        return self._detect_opencv_dnn(bgr)

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._mp_detector is not None:
            try:
                self._mp_detector.close()
            except Exception:
                pass
            self._mp_detector = None

    def __enter__(self) -> FaceDetector:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

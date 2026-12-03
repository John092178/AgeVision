"""Shared age-estimation inference engine for images, webcam, and Streamlit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from agedet.data.transforms import get_transforms
from agedet.detection.face_detector import FaceDetection, FaceDetector, _to_bgr
from agedet.models.cnn import build_model
from agedet.utils.config import get_project_root, load_config, resolve_path


@dataclass(frozen=True)
class FacePrediction:
    """A detected face and its predicted age."""

    box: tuple[int, int, int, int]
    confidence: float
    age: float
    backend: str = "none"

    @property
    def width(self) -> int:
        return max(0, self.box[2] - self.box[0])

    @property
    def height(self) -> int:
        return max(0, self.box[3] - self.box[1])

    @property
    def area(self) -> int:
        return self.width * self.height


def _resolve_device(device: str) -> torch.device:
    """Resolve ``auto``/``cpu``/``cuda`` into a torch device."""
    key = device.lower()
    if key == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if key.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(key)


class AgePredictor:
    """Load a trained checkpoint and predict ages for faces in an image."""

    def __init__(
        self,
        config_path: str | Path = "configs/resnet50.yaml",
        checkpoint_path: str | Path | None = None,
        device: str = "auto",
        detector: FaceDetector | None = None,
        detect_faces: bool = True,
    ) -> None:
        self.root = get_project_root()
        self.config: dict[str, Any] = load_config(config_path)
        self.device = _resolve_device(device)
        self.config_path = str(config_path)

        out_cfg = self.config.get("output", {})
        exp_name = str(
            self.config.get(
                "experiment_name",
                f"{self.config['model']['backbone']}_{self.config['model']['head_type']}",
            )
        )
        self.experiment_name = exp_name

        if checkpoint_path is None:
            checkpoint_path = (
                resolve_path(out_cfg.get("checkpoints_dir", "experiments/checkpoints"), root=self.root)
                / f"{exp_name}_best.pt"
            )
        else:
            checkpoint_path = resolve_path(checkpoint_path, root=self.root)
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        checkpoint = torch.load(
            self.checkpoint_path, map_location=self.device, weights_only=False
        )
        self.model = build_model(self.config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.transform = get_transforms(self.config, "inference")
        data_cfg = self.config["data"]
        self.image_size = int(data_cfg.get("image_size", 224))
        self.crop_margin = float(data_cfg.get("crop_margin", 0.2))

        if detector is not None:
            self.detector = detector
            self._owns_detector = False
        elif detect_faces:
            self.detector = FaceDetector(config=self.config)
            self._owns_detector = True
        else:
            self.detector = None
            self._owns_detector = False

    def close(self) -> None:
        """Release detector resources owned by this predictor."""
        if self._owns_detector and self.detector is not None:
            self.detector.close()
            self.detector = None

    def __enter__(self) -> AgePredictor:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _crop_with_margin(
        self,
        image_bgr: np.ndarray,
        box: tuple[int, int, int, int],
    ) -> np.ndarray:
        """Expand a face box by ``crop_margin`` and crop it from ``image_bgr``."""
        h, w = image_bgr.shape[:2]
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        dx, dy = int(round(bw * self.crop_margin)), int(round(bh * self.crop_margin))
        nx1, ny1 = max(0, x1 - dx), max(0, y1 - dy)
        nx2, ny2 = min(w, x2 + dx), min(h, y2 + dy)
        if nx2 <= nx1 or ny2 <= ny1:
            return image_bgr
        return image_bgr[ny1:ny2, nx1:nx2]

    def _predict_crops(self, crops: list[np.ndarray]) -> list[float]:
        """Run the model on a batch of BGR face crops."""
        if not crops:
            return []
        tensors = []
        for crop in crops:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            tensors.append(self.transform(Image.fromarray(rgb)))
        batch = torch.stack(tensors).to(self.device)
        with torch.inference_mode():
            ages = self.model.predict_age(batch)
        return [float(a) for a in ages.detach().cpu().reshape(-1).tolist()]

    def predict(
        self,
        image: np.ndarray,
        color_format: str = "rgb",
        detect_faces: bool | None = None,
        fallback_full_image: bool = True,
    ) -> list[FacePrediction]:
        """Detect faces and predict an age for each one.

        ``color_format`` describes the input: ``rgb``, ``bgr``, ``gray`` or ``rgba``.
        If no face is detected and ``fallback_full_image`` is true, the full image
        is treated as a single face.
        """
        bgr = _to_bgr(image, color_format=color_format)
        if bgr is None:
            raise ValueError("Unsupported or empty image array.")

        use_detector = self.detector is not None if detect_faces is None else bool(detect_faces)
        detections: list[FaceDetection] = []
        if use_detector and self.detector is not None:
            detections = self.detector.detect(bgr, color_format="bgr")

        if not detections:
            if not fallback_full_image:
                return []
            h, w = bgr.shape[:2]
            detections = [FaceDetection(box=(0, 0, w, h), confidence=1.0, backend="none")]

        crops = [self._crop_with_margin(bgr, det.box) for det in detections]
        ages = self._predict_crops(crops)
        return [
            FacePrediction(
                box=det.box,
                confidence=float(det.confidence),
                age=float(age),
                backend=det.backend,
            )
            for det, age in zip(detections, ages)
        ]

    def predict_single(
        self,
        image: np.ndarray,
        color_format: str = "rgb",
        detect_faces: bool | None = None,
    ) -> FacePrediction | None:
        """Return the most confident face prediction, or ``None``."""
        predictions = self.predict(image, color_format=color_format, detect_faces=detect_faces)
        if not predictions:
            return None
        return max(predictions, key=lambda p: (p.confidence, p.area))


def draw_predictions(
    image_bgr: np.ndarray,
    predictions: list[FacePrediction],
    show_confidence: bool = True,
) -> np.ndarray:
    """Return a BGR copy of ``image_bgr`` with boxes and age labels drawn."""
    output = image_bgr.copy()
    image_h, image_w = output.shape[:2]
    for pred in predictions:
        x1, y1, x2, y2 = pred.box
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{pred.age:.1f} yrs"
        if show_confidence:
            label += f" ({pred.confidence:.2f})"
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        label_h = text_h + 8
        if y1 - label_h >= 0:
            label_top, label_bottom = y1 - label_h, y1
            baseline = y1 - 4
        else:
            label_top, label_bottom = y1, y1 + label_h
            baseline = y1 + text_h + 4
        label_right = min(image_w, x1 + text_w + 8)
        label_bottom = min(image_h, label_bottom)
        cv2.rectangle(output, (x1, label_top), (label_right, label_bottom), (0, 255, 0), -1)
        cv2.putText(
            output,
            label,
            (x1 + 4, baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
    return output

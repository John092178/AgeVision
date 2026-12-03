"""Preprocess UTKFace images: detect/crop faces with fallback resize to 224x224."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from agedet.detection.face_detector import FaceDetector
from agedet.utils.config import get_project_root, load_config, resolve_path

logger = logging.getLogger(__name__)


def _expand_and_crop(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    margin: float,
) -> np.ndarray:
    """Expand bounding box by ``margin`` fraction and crop from ``image``."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    dx = int(round(bw * margin))
    dy = int(round(bh * margin))

    nx1 = max(0, x1 - dx)
    ny1 = max(0, y1 - dy)
    nx2 = min(w, x2 + dx)
    ny2 = min(h, y2 + dy)

    if nx2 <= nx1 or ny2 <= ny1:
        return image
    return image[ny1:ny2, nx1:nx2]


def _resize_image(image: np.ndarray, size: int) -> np.ndarray:
    """Resize BGR image to ``(size, size)`` using appropriate interpolation."""
    h, w = image.shape[:2]
    interp = cv2.INTER_AREA if (h > size or w > size) else cv2.INTER_LINEAR
    return cv2.resize(image, (size, size), interpolation=interp)


def preprocess_dataset(
    config: dict[str, Any],
    limit: int | None = None,
) -> pd.DataFrame:
    """Run face detection/cropping with full-image resize fallback across metadata CSV."""
    root = get_project_root()
    data_cfg = config["data"]
    metadata_csv = resolve_path(data_cfg["metadata_csv"], root=root)
    processed_dir = resolve_path(data_cfg["processed_dir"], root=root)
    manifest_csv = resolve_path(data_cfg["processed_manifest_csv"], root=root)
    image_size = int(data_cfg.get("image_size", 224))
    crop_margin = float(data_cfg.get("crop_margin", 0.2))

    if not metadata_csv.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")

    df = pd.read_csv(metadata_csv)
    if limit is not None and limit > 0:
        df = df.head(limit).copy()

    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest_csv.parent.mkdir(parents=True, exist_ok=True)

    counts = {
        "detected": 0,
        "detected_mediapipe": 0,
        "detected_opencv_dnn": 0,
        "fallback_resize": 0,
        "unreadable": 0,
    }
    records: list[dict[str, Any]] = []

    with FaceDetector(config=config) as detector:
        for row in tqdm(df.itertuples(index=False), total=len(df), desc="Preprocessing"):
            raw_rel = str(row.path)
            raw_abs = resolve_path(raw_rel, root=root)
            image = cv2.imread(str(raw_abs), cv2.IMREAD_UNCHANGED)

            if image is None or image.size == 0:
                counts["unreadable"] += 1
                logger.warning("Unreadable image skipped: %s", raw_rel)
                continue

            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif image.ndim == 3 and image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)

            detections = detector.detect(image, color_format="bgr")
            if detections:
                best = detections[0]
                cropped = _expand_and_crop(image, best.box, margin=crop_margin)
                out_img = _resize_image(cropped, image_size)
                mode = "detected"
                backend = best.backend
                confidence = float(best.confidence)
                counts["detected"] += 1
                backend_key = f"detected_{backend}"
                if backend_key in counts:
                    counts[backend_key] += 1
            else:
                out_img = _resize_image(image, image_size)
                mode = "fallback_resize"
                backend = "none"
                confidence = 0.0
                counts["fallback_resize"] += 1

            out_path = processed_dir / Path(raw_rel).name
            ok = cv2.imwrite(str(out_path), out_img)
            if not ok:
                counts["unreadable"] += 1
                logger.warning("Failed to write processed image: %s", out_path)
                continue

            out_rel = out_path.resolve().relative_to(root).as_posix()
            records.append(
                {
                    "path": out_rel,
                    "raw_path": raw_rel,
                    "age": int(row.age),
                    "gender": int(row.gender),
                    "race": int(row.race),
                    "preprocess_mode": mode,
                    "detector_backend": backend,
                    "confidence": round(confidence, 4),
                }
            )

    manifest_df = pd.DataFrame(records)
    manifest_df.to_csv(manifest_csv, index=False)

    logger.info(
        "Preprocessing summary: total=%d, detected=%d (mediapipe=%d, opencv_dnn=%d), "
        "fallback_resize=%d, unreadable=%d",
        len(manifest_df),
        counts["detected"],
        counts["detected_mediapipe"],
        counts["detected_opencv_dnn"],
        counts["fallback_resize"],
        counts["unreadable"],
    )
    print(
        f"Processed {len(manifest_df)} images -> {processed_dir}\n"
        f"  Face detected: {counts['detected']} "
        f"(mediapipe: {counts['detected_mediapipe']}, opencv_dnn: {counts['detected_opencv_dnn']})\n"
        f"  Fallback (original resized to {image_size}x{image_size}): {counts['fallback_resize']}\n"
        f"  Unreadable/skipped: {counts['unreadable']}\n"
        f"  Manifest saved -> {manifest_csv}"
    )
    return manifest_df


def main() -> None:
    """CLI entry point for dataset preprocessing."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Preprocess UTKFace images.")
    parser.add_argument("--config", type=str, default="configs/data.yaml", help="Path to YAML config.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max images for smoke test.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    preprocess_dataset(cfg, limit=args.limit)


if __name__ == "__main__":
    main()

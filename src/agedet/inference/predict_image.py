"""Single-image age prediction inference."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2

from agedet.inference.engine import AgePredictor, draw_predictions
from agedet.utils.config import resolve_path


def predict_image_file(
    image_path: str | Path,
    config_path: str | Path = "configs/resnet50.yaml",
    checkpoint_path: str | Path | None = None,
    output_path: str | Path | None = None,
    device: str = "auto",
    detect_faces: bool = True,
    fallback_full_image: bool = True,
) -> list[dict]:
    """Predict ages for an image file, optionally saving an annotated copy."""
    resolved_image = resolve_path(image_path)
    image_bgr = cv2.imread(str(resolved_image))
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {resolved_image}")

    with AgePredictor(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        device=device,
        detect_faces=detect_faces,
    ) as predictor:
        predictions = predictor.predict(
            image_bgr,
            color_format="bgr",
            detect_faces=detect_faces,
            fallback_full_image=fallback_full_image,
        )

    if output_path is not None:
        resolved_output = resolve_path(output_path)
        resolved_output.parent.mkdir(parents=True, exist_ok=True)
        annotated = draw_predictions(image_bgr, predictions)
        if not cv2.imwrite(str(resolved_output), annotated):
            raise OSError(f"Failed to write annotated image: {resolved_output}")

    return [asdict(pred) for pred in predictions]


def main() -> None:
    """CLI entry point for single-image inference."""
    parser = argparse.ArgumentParser(description="Predict age from a single face image.")
    parser.add_argument("--image", type=str, required=True, help="Path to the input image.")
    parser.add_argument("--config", type=str, default="configs/resnet50.yaml", help="Model config YAML.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint override.")
    parser.add_argument("--output", type=str, default=None, help="Optional annotated output image.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--no-face-detection", action="store_true", help="Predict on the full image.")
    parser.add_argument("--no-fallback", action="store_true", help="Do not use the full image when no face is found.")
    parser.add_argument("--json", action="store_true", help="Print predictions as JSON.")
    args = parser.parse_args()

    try:
        predictions = predict_image_file(
            image_path=args.image,
            config_path=args.config,
            checkpoint_path=args.checkpoint,
            output_path=args.output,
            device=args.device,
            detect_faces=not args.no_face_detection,
            fallback_full_image=not args.no_fallback,
        )
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    if args.json:
        print(json.dumps({"image": args.image, "predictions": predictions}, indent=2))
        return

    if not predictions:
        print("No face detected.")
        return

    print(f"Image: {args.image}")
    for index, pred in enumerate(predictions, start=1):
        x1, y1, x2, y2 = pred["box"]
        print(
            f"  Face {index}: age={pred['age']:.1f} yrs | "
            f"confidence={pred['confidence']:.3f} | "
            f"box=({x1}, {y1}, {x2}, {y2}) | backend={pred['backend']}"
        )
    if args.output:
        print(f"Annotated image saved -> {resolve_path(args.output)}")


if __name__ == "__main__":
    main()

"""Real-time webcam age estimation inference."""

from __future__ import annotations

import argparse
import sys
import time

import cv2

from agedet.inference.engine import AgePredictor, draw_predictions


def run_webcam(
    config_path: str = "configs/resnet50.yaml",
    checkpoint_path: str | None = None,
    camera_index: int = 0,
    width: int = 1280,
    height: int = 720,
    device: str = "auto",
    detect_faces: bool = True,
    flip: bool = True,
    every: int = 1,
    window_name: str = "AgeVision",
) -> None:
    """Open a webcam and display age predictions until ``q`` or Esc is pressed."""
    predictor = AgePredictor(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        device=device,
        detect_faces=detect_faces,
    )
    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        predictor.close()
        raise RuntimeError(f"Could not open camera index {camera_index}.")

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    every = max(1, int(every))
    last_predictions = []
    frame_index = 0
    started = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if flip:
                frame = cv2.flip(frame, 1)

            if frame_index % every == 0:
                last_predictions = predictor.predict(
                    frame,
                    color_format="bgr",
                    detect_faces=detect_faces,
                )

            annotated = draw_predictions(frame, last_predictions)
            frame_index += 1
            fps = frame_index / max(1e-6, time.perf_counter() - started)
            cv2.putText(
                annotated,
                f"FPS: {fps:.1f}",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        predictor.close()


def main() -> None:
    """CLI entry point for webcam inference."""
    parser = argparse.ArgumentParser(description="Run real-time webcam age estimation.")
    parser.add_argument("--config", type=str, default="configs/resnet50.yaml", help="Model config YAML.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint override.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index.")
    parser.add_argument("--width", type=int, default=1280, help="Requested capture width.")
    parser.add_argument("--height", type=int, default=720, help="Requested capture height.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--no-face-detection", action="store_true", help="Predict on the full frame.")
    parser.add_argument("--no-flip", action="store_true", help="Disable horizontal mirroring.")
    parser.add_argument("--every", type=int, default=1, help="Run inference every N frames.")
    parser.add_argument("--window-name", type=str, default="AgeVision", help="OpenCV window title.")
    args = parser.parse_args()

    try:
        run_webcam(
            config_path=args.config,
            checkpoint_path=args.checkpoint,
            camera_index=args.camera,
            width=args.width,
            height=args.height,
            device=args.device,
            detect_faces=not args.no_face_detection,
            flip=not args.no_flip,
            every=args.every,
            window_name=args.window_name,
        )
    except (FileNotFoundError, RuntimeError, ValueError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()

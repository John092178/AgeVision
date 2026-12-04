"""Streamlit web application for age estimation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from agedet.inference.engine import AgePredictor, draw_predictions
from agedet.utils.config import get_project_root, load_config, resolve_path

CONFIG_OPTIONS = {
    "ResNet50 — regression": "configs/resnet50.yaml",
    "ResNet50 — DEX": "configs/resnet50_dex.yaml",
    "EfficientNet-B0 — DEX": "configs/efficientnet.yaml",
}


@st.cache_resource(show_spinner="Loading model…")
def get_predictor(config_path: str, checkpoint_path: str | None, device: str) -> AgePredictor:
    """Load and cache one predictor per (config, checkpoint, device)."""
    return AgePredictor(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        device=device,
        detect_faces=True,
    )


@st.cache_data(show_spinner=False)
def load_examples() -> list[dict]:
    """Load the full held-out test split for the built-in demo.

    The rows are shuffled once with a fixed seed so "Show another test
    example" walks through the whole split in a varied but reproducible
    order instead of only the first few rows.
    """
    csv_path = get_project_root() / "data" / "splits" / "test.csv"
    if not csv_path.is_file():
        return []
    df = pd.read_csv(csv_path)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df[["path", "age", "gender", "race"]].to_dict("records")


def default_checkpoint(config: dict) -> str:
    """Return the conventional best-checkpoint path for a config."""
    out_cfg = config.get("output", {})
    exp_name = str(
        config.get(
            "experiment_name",
            f"{config['model']['backbone']}_{config['model']['head_type']}",
        )
    )
    checkpoint_dir = out_cfg.get("checkpoints_dir", "experiments/checkpoints")
    return str(Path(checkpoint_dir) / f"{exp_name}_best.pt")


def main() -> None:
    """Render the Streamlit age-estimation demo."""
    st.set_page_config(page_title="AgeVision", layout="wide")
    st.title("AgeVision — Facial Age Estimation")
    st.caption(
        "UTKFace age estimation with a ResNet50/EfficientNet backbone. "
        "Upload a face image or use a held-out test example."
    )

    with st.sidebar:
        st.header("Model")
        model_label = st.selectbox("Architecture", list(CONFIG_OPTIONS), index=0)
        config_path = CONFIG_OPTIONS[model_label]
        config = load_config(config_path)
        checkpoint = st.text_input("Checkpoint", value=default_checkpoint(config))
        device = st.selectbox("Device", ["auto", "cpu", "cuda"], index=0)
        detect_faces = st.checkbox("Detect and crop faces", value=True)
        st.divider()
        st.caption("Tip: use `CUDA_VISIBLE_DEVICES=\"\"` for a CPU-only demo.")

    checkpoint_resolved = resolve_path(checkpoint) if checkpoint else None
    if checkpoint_resolved is None or not checkpoint_resolved.is_file():
        st.error(f"Checkpoint not found: {checkpoint_resolved or '(empty)'}")
        st.stop()

    try:
        predictor = get_predictor(config_path, str(checkpoint_resolved), device)
    except Exception as exc:  # noqa: BLE001 - surface load errors in the UI
        st.error(f"Could not load the model: {exc}")
        st.stop()

    examples = load_examples()
    uploaded = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png", "bmp"])

    true_age: int | None = None
    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        source = f"Uploaded: {uploaded.name}"
    elif examples:
        if "example_index" not in st.session_state:
            st.session_state.example_index = 0
        if st.button("Show another test example"):
            st.session_state.example_index = (
                st.session_state.example_index + 1
            ) % len(examples)
        st.caption(
            f"Test example {st.session_state.example_index + 1} of {len(examples)}"
        )
        example = examples[st.session_state.example_index]
        image_path = resolve_path(example["path"])
        if not image_path.is_file():
            st.error(f"Example image not found: {image_path}")
            st.stop()
        image = Image.open(image_path).convert("RGB")
        source = f"Test example: {image_path.name}"
        true_age = int(example["age"])
    else:
        st.warning("No uploaded image and no test split found.")
        st.stop()

    rgb = np.array(image)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    predictions = predictor.predict(
        bgr,
        color_format="bgr",
        detect_faces=detect_faces,
        fallback_full_image=True,
    )
    annotated_rgb = cv2.cvtColor(draw_predictions(bgr, predictions), cv2.COLOR_BGR2RGB)

    left, right = st.columns([3, 2])
    with left:
        st.image(annotated_rgb, caption=source, width="stretch")
    with right:
        st.subheader("Prediction")
        if predictions:
            top = max(predictions, key=lambda p: (p.confidence, p.area))
            st.metric("Predicted age", f"{top.age:.1f} yrs")
            if true_age is not None:
                st.metric("True age", f"{true_age} yrs")
                st.caption(f"Absolute error: {abs(top.age - true_age):.1f} yrs")
            else:
                st.metric("Face confidence", f"{top.confidence:.2f}")
            st.caption(f"Faces detected: {len(predictions)}")
            if top.backend == "none":
                st.info("No face was detected; the full image was scored.")
        else:
            st.warning("No face detected. Enable face detection or try a clearer image.")

    if predictions:
        st.subheader("Detected faces")
        rows = [
            {
                "Face": index + 1,
                "Predicted age": round(pred.age, 2),
                "Confidence": round(pred.confidence, 3),
                "Box (x1, y1, x2, y2)": pred.box,
                "Backend": pred.backend,
            }
            for index, pred in enumerate(predictions)
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with st.expander("Model details"):
        st.write(
            {
                "config": config_path,
                "experiment": config.get("experiment_name"),
                "checkpoint": str(checkpoint_resolved),
                "device": str(predictor.device),
                "image_size": config.get("data", {}).get("image_size", 224),
                "head_type": config.get("model", {}).get("head_type"),
            }
        )


if __name__ == "__main__":
    main()

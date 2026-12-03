"""Visualization utilities: Grad-CAM overlays and evaluation plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from agedet.models.cnn import AgeEstimatorCNN

sns.set_theme(style="whitegrid")


class GradCAM:
    """Compute Grad-CAM saliency maps for ``AgeEstimatorCNN``."""

    def __init__(self, model: AgeEstimatorCNN, target_layer: torch.nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = target_layer if target_layer is not None else model.get_target_layer()
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module: torch.nn.Module, _inp: Any, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _save_gradient(
        self,
        _module: torch.nn.Module,
        _grad_input: Any,
        grad_output: tuple[torch.Tensor, ...],
    ) -> None:
        self._gradients = grad_output[0].detach()

    def generate(self, input_tensor: torch.Tensor) -> tuple[np.ndarray, float]:
        """Generate normalized ``(H, W)`` heatmap in ``[0, 1]`` and predicted age."""
        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)

        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        # Ensure backbone parameters require grad temporarily if frozen during smoke checks
        prev_flags = [p.requires_grad for p in self.model.parameters()]
        for p in self.model.parameters():
            p.requires_grad_(True)

        try:
            with torch.enable_grad():
                output = self.model(input_tensor)
                pred_age = self.model.output_to_age(output)[0]
                pred_age.backward()

            assert self._activations is not None and self._gradients is not None
            weights = self._gradients.mean(dim=(2, 3), keepdim=True)
            cam = torch.sum(weights * self._activations, dim=1).squeeze(0)
            cam = torch.relu(cam).cpu().numpy()

            h, w = input_tensor.shape[2], input_tensor.shape[3]
            cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
            cam_min, cam_max = float(cam_resized.min()), float(cam_resized.max())
            if cam_max > cam_min:
                cam_norm = (cam_resized - cam_min) / (cam_max - cam_min)
            else:
                cam_norm = np.zeros_like(cam_resized, dtype=np.float32)

            return cam_norm.astype(np.float32), float(pred_age.detach().cpu().item())
        finally:
            for p, flag in zip(self.model.parameters(), prev_flags):
                p.requires_grad_(flag)
            self.model.train(was_training)

    def close(self) -> None:
        """Remove registered forward and backward hooks."""
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def __enter__(self) -> GradCAM:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def overlay_gradcam(rgb_image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a ``[0, 1]`` heatmap onto a uint8 RGB image and return RGB uint8 overlay."""
    if rgb_image.dtype != np.uint8:
        rgb_image = np.clip(rgb_image, 0, 255).astype(np.uint8)
    h, w = rgb_image.shape[:2]
    hm_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
    hm_uint8 = np.uint8(np.clip(hm_resized * 255.0, 0, 255))
    colored_bgr = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(rgb_image, 1.0 - alpha, colored_rgb, alpha, 0)
    return blended


def plot_predicted_vs_true(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    output_path: Path,
) -> None:
    """Save predicted vs. true age scatter plot."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(y_true, y_pred, alpha=0.28, s=14, color="royalblue", edgecolors="none")
    max_val = max(float(np.max(y_true)), float(np.max(y_pred)), 100.0)
    ax.plot([0, max_val], [0, max_val], "r--", linewidth=1.5, label="Ideal (y = x)")
    ax.set_title(title)
    ax.set_xlabel("True Age (years)")
    ax.set_ylabel("Predicted Age (years)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_error_histogram(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    output_path: Path,
) -> None:
    """Save signed prediction error (y_pred - y_true) histogram."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    errors = y_pred - y_true
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.histplot(errors, bins=40, kde=True, color="darkorange", ax=ax)
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.2, label="Zero error")
    ax.axvline(float(np.mean(errors)), color="red", linestyle=":", linewidth=1.5, label=f"Mean={np.mean(errors):.2f}")
    ax.set_title(title)
    ax.set_xlabel("Prediction Error (Predicted - True Age, years)")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_failure_cases(
    images: list[np.ndarray],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    title: str = "Failure Cases",
    num_samples: int = 20,
    cols: int = 4,
) -> None:
    """Save a grid of the ``num_samples`` largest absolute-error samples.

    ``images``, ``y_true`` and ``y_pred`` must be aligned and already restricted
    to the samples to display (or pass all samples and let this function rank
    them).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if not (len(images) == len(yt) == len(yp)):
        raise ValueError("images, y_true and y_pred must have equal length")
    if not images:
        raise ValueError("No images supplied for failure-case plot")

    errors = np.abs(yt - yp)
    order = np.argsort(errors)[::-1][: min(int(num_samples), len(errors))]
    n = len(order)
    rows = max(1, (n + cols - 1) // cols)

    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 4.3 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, idx in zip(axes_flat, order):
        ax.imshow(images[int(idx)])
        ax.set_title(
            f"True: {yt[int(idx)]:.0f} | Pred: {yp[int(idx)]:.1f}\n"
            f"|Error|: {errors[int(idx)]:.1f}",
            fontsize=9,
        )
        ax.axis("off")
    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_mae_by_age_group(
    age_group_metrics: dict[str, dict[str, float | int]],
    title: str,
    output_path: Path,
) -> None:
    """Save bar chart of MAE per age group."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    groups = list(age_group_metrics.keys())
    maes = [float(age_group_metrics[g]["mae"]) for g in groups]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(x=groups, y=maes, hue=groups, palette="viridis", legend=False, ax=ax)
    for i, val in enumerate(maes):
        ax.text(i, val + 0.15, f"{val:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_title(title)
    ax.set_xlabel("Age Group (years)")
    ax.set_ylabel("MAE (years)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

"""Evaluate trained CNN models on test split and generate metrics JSON + plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from agedet.data.dataset import UTKFaceDataset
from agedet.data.transforms import get_transforms
from agedet.models.cnn import build_model
from agedet.utils.config import get_project_root, load_config, resolve_path
from agedet.utils.metrics import compute_regression_metrics, compute_subgroup_metrics
from agedet.utils.visualization import (
    GradCAM,
    overlay_gradcam,
    plot_error_histogram,
    plot_failure_cases,
    plot_mae_by_age_group,
    plot_predicted_vs_true,
)


def _save_gradcam_grid(
    model: torch.nn.Module,
    dataset: UTKFaceDataset,
    preds: np.ndarray,
    device: torch.device,
    output_path: Path,
    num_samples: int = 8,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    indices = np.linspace(0, len(dataset) - 1, num=min(num_samples, len(dataset)), dtype=int)
    cols = 4
    rows = max(1, (len(indices) + cols - 1) // cols)

    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.4 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    with GradCAM(model) as gradcam:
        for ax, idx in zip(axes_flat, indices):
            tensor, age_t, _ = dataset[int(idx)]
            meta = dataset.get_metadata(int(idx))
            with Image.open(resolve_path(meta["path"])) as im:
                rgb = np.array(im.convert("RGB"))
            heatmap, pred_age = gradcam.generate(tensor.unsqueeze(0).to(device))
            overlay = overlay_gradcam(rgb, heatmap, alpha=0.45)
            ax.imshow(overlay)
            ax.set_title(f"True: {int(age_t.item())} | Pred: {pred_age:.1f}", fontsize=9)
            ax.axis("off")

    for ax in axes_flat[len(indices) :]:
        ax.axis("off")

    plt.suptitle("Grad-CAM Facial Saliency Overlays", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_failure_cases(
    dataset: UTKFaceDataset,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    exp_name: str,
    output_path: Path,
    num_samples: int = 20,
) -> None:
    """Save the largest-error samples (true vs predicted age) as an image grid."""
    errors = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    top_indices = np.argsort(errors)[::-1][: min(int(num_samples), len(errors))]

    images: list[np.ndarray] = []
    for idx in top_indices:
        meta = dataset.get_metadata(int(idx))
        with Image.open(resolve_path(meta["path"])) as im:
            images.append(np.array(im.convert("RGB")))

    plot_failure_cases(
        images,
        np.asarray(y_true)[top_indices],
        np.asarray(y_pred)[top_indices],
        output_path,
        title=f"{exp_name}: Top {len(top_indices)} Largest Test Errors",
        num_samples=num_samples,
    )


def evaluate_model(
    config: dict[str, Any],
    checkpoint_path: str | Path | None = None,
    split: str = "test",
    max_samples: int | None = None,
    suffix: str = "",
) -> dict[str, Any]:
    """Run model evaluation on ``split`` and save metrics JSON, CSV predictions, and plots."""
    root = get_project_root()
    data_cfg = config["data"]
    out_cfg = config["output"]
    exp_name = str(
        config.get("experiment_name", f"{config['model']['backbone']}_{config['model']['head_type']}")
    )
    if suffix:
        exp_name = f"{exp_name}{suffix}"

    ckpt_resolved = (
        resolve_path(checkpoint_path, root=root)
        if checkpoint_path is not None
        else resolve_path(out_cfg["checkpoints_dir"], root=root) / f"{exp_name}_best.pt"
    )
    if not ckpt_resolved.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_resolved}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_resolved, map_location=device, weights_only=False)

    model = build_model(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    splits_dir = resolve_path(data_cfg["splits_dir"], root=root)
    eval_ds = UTKFaceDataset(
        csv_path=splits_dir / f"{split}.csv",
        transform=get_transforms(config, "test"),
        root=root,
        max_samples=max_samples,
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=int(config["training"].get("batch_size", 32)),
        shuffle=False,
        num_workers=0,
    )

    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    with torch.no_grad():
        for images, ages, _ in tqdm(eval_loader, desc=f"Evaluating {exp_name} ({split})"):
            images = images.to(device)
            pred_ages = model.predict_age(images).float().cpu().numpy()
            preds.append(pred_ages)
            targets.append(ages.numpy())

    y_pred = np.clip(np.concatenate(preds), 0.0, 116.0)
    y_true = np.concatenate(targets)

    overall = compute_regression_metrics(y_true, y_pred)
    df = eval_ds.df
    subgroups = compute_subgroup_metrics(
        y_true,
        y_pred,
        genders=df["gender"].to_numpy(),
        races=df["race"].to_numpy(),
        age_bins=data_cfg.get("age_bins"),
        age_labels=data_cfg.get("age_bin_labels"),
    )

    results_dir = resolve_path(out_cfg["results_dir"], root=root)
    plots_dir = results_dir / "plots" / exp_name
    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    plot_predicted_vs_true(
        y_true,
        y_pred,
        title=f"{exp_name}: Predicted vs True Age (MAE={overall['mae']:.2f})",
        output_path=plots_dir / "pred_vs_true.png",
    )
    plot_error_histogram(
        y_true,
        y_pred,
        title=f"{exp_name}: Prediction Error Distribution",
        output_path=plots_dir / "error_histogram.png",
    )
    plot_mae_by_age_group(
        subgroups["age_group"],
        title=f"{exp_name}: Test MAE by Age Group",
        output_path=plots_dir / "mae_by_age_group.png",
    )
    failure_cases_path = (
        get_project_root() / "report" / "figures" / f"failure_cases_{exp_name}.png"
    )
    _save_failure_cases(eval_ds, y_true, y_pred, exp_name, failure_cases_path)
    _save_gradcam_grid(model, eval_ds, y_pred, device, plots_dir / "gradcam_samples.png")

    preds_df = df[["path", "age", "gender", "race", "age_group"]].copy()
    preds_df["y_pred"] = np.round(y_pred, 4)
    preds_df["abs_error"] = np.round(np.abs(y_true - y_pred), 4)
    preds_csv = results_dir / f"{exp_name}_{split}_predictions.csv"
    preds_df.to_csv(preds_csv, index=False)

    payload: dict[str, Any] = {
        "experiment_name": exp_name,
        "checkpoint": str(ckpt_resolved.relative_to(root).as_posix()),
        "best_epoch": int(ckpt.get("epoch", -1)),
        "split": split,
        "num_samples": int(len(eval_ds)),
        "model": config["model"],
        "metrics": {k: round(v, 4) for k, v in overall.items()},
        "subgroups": subgroups,
    }
    eval_json = results_dir / f"{exp_name}_eval.json"
    with eval_json.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print(
        f"Evaluation '{exp_name}' ({split}, n={len(eval_ds)}):\n"
        f"  MAE={overall['mae']:.3f}, RMSE={overall['rmse']:.3f}, "
        f"CS@5={overall['cs_5']:.2f}%, CS@10={overall['cs_10']:.2f}%\n"
        f"  Saved JSON -> {eval_json}\n"
        f"  Saved plots -> {plots_dir}\n"
        f"  Saved failure cases -> {failure_cases_path}"
    )
    return payload


def main() -> None:
    """CLI entry point for model evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate trained CNN age estimator.")
    parser.add_argument("--config", type=str, default="configs/resnet50.yaml", help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint override.")
    parser.add_argument("--split", type=str, default="test", help="Split name: test or val.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional sample limit.")
    parser.add_argument("--suffix", type=str, default="", help="Optional experiment name suffix.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    evaluate_model(
        cfg,
        checkpoint_path=args.checkpoint,
        split=args.split,
        max_samples=args.max_samples,
        suffix=args.suffix,
    )


if __name__ == "__main__":
    main()

"""Classical CV baseline using HOG (+ optional LBP) features with SVR or Random Forest."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import hog, local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from tqdm import tqdm

from agedet.utils.config import get_project_root, load_config, resolve_path
from agedet.utils.metrics import compute_regression_metrics, compute_subgroup_metrics
from agedet.utils.seed import set_seed


def extract_lbp_grid_histogram(
    gray: np.ndarray,
    n_points: int = 8,
    radius: int = 1,
    grid_shape: tuple[int, int] = (4, 4),
) -> np.ndarray:
    """Compute spatially pooled uniform LBP histograms over a grid."""
    lbp = local_binary_pattern(gray, P=n_points, R=radius, method="uniform")
    n_bins = n_points + 2
    gh, gw = grid_shape
    h, w = gray.shape[:2]
    cell_h = max(1, h // gh)
    cell_w = max(1, w // gw)

    histograms: list[np.ndarray] = []
    for r in range(gh):
        for c in range(gw):
            y1 = r * cell_h
            y2 = h if r == gh - 1 else (r + 1) * cell_h
            x1 = c * cell_w
            x2 = w if c == gw - 1 else (c + 1) * cell_w
            patch = lbp[y1:y2, x1:x2]
            hist, _ = np.histogram(patch.ravel(), bins=np.arange(0, n_bins + 1), range=(0, n_bins))
            hist = hist.astype(np.float32)
            total = hist.sum()
            if total > 0:
                hist /= total
            histograms.append(hist)
    return np.concatenate(histograms, axis=0)


def extract_features_for_split(
    df: pd.DataFrame,
    config: dict[str, Any],
    root: Path,
    desc: str = "Extracting features",
) -> tuple[np.ndarray, np.ndarray]:
    """Load grayscale images from ``df`` and compute HOG (+ optional LBP) feature matrix."""
    data_cfg = config["data"]
    image_size = int(data_cfg.get("image_size", 128))
    feat_cfg = config.get("features", {})
    hog_cfg = feat_cfg.get("hog", {})
    lbp_cfg = feat_cfg.get("lbp", {})

    orientations = int(hog_cfg.get("orientations", 9))
    ppc = tuple(int(x) for x in hog_cfg.get("pixels_per_cell", [16, 16]))
    cpb = tuple(int(x) for x in hog_cfg.get("cells_per_block", [2, 2]))

    use_lbp = bool(lbp_cfg.get("enabled", True))
    lbp_radius = int(lbp_cfg.get("radius", 1))
    lbp_points = int(lbp_cfg.get("n_points", 8))
    lbp_grid = tuple(int(x) for x in lbp_cfg.get("grid_shape", [4, 4]))

    features: list[np.ndarray] = []
    targets: list[float] = []

    for row in tqdm(df.itertuples(index=False), total=len(df), desc=desc):
        img_path = resolve_path(str(row.path), root=root)
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f"Failed to read processed image: {img_path}")
        if gray.shape[:2] != (image_size, image_size):
            gray = cv2.resize(gray, (image_size, image_size), interpolation=cv2.INTER_AREA)

        hog_feat = hog(
            gray,
            orientations=orientations,
            pixels_per_cell=ppc,
            cells_per_block=cpb,
            block_norm="L2-Hys",
            feature_vector=True,
        ).astype(np.float32)

        if use_lbp:
            lbp_feat = extract_lbp_grid_histogram(
                gray,
                n_points=lbp_points,
                radius=lbp_radius,
                grid_shape=lbp_grid,
            )
            combined = np.concatenate([hog_feat, lbp_feat], axis=0)
        else:
            combined = hog_feat

        features.append(combined)
        targets.append(float(row.age))

    return np.vstack(features), np.asarray(targets, dtype=np.float32)


def build_regressor_pipeline(config: dict[str, Any]) -> Pipeline:
    """Create a scikit-learn Pipeline with scaler, optional PCA, and SVR or RandomForest."""
    seed = int(config.get("seed", 42))
    model_cfg = config["model"]
    model_type = str(model_cfg.get("type", "svr")).lower()
    pca_components = model_cfg.get("pca_components")

    steps: list[tuple[str, Any]] = [("scaler", StandardScaler())]
    if pca_components is not None and int(pca_components) > 0:
        steps.append(("pca", PCA(n_components=int(pca_components), random_state=seed)))

    if model_type == "svr":
        regressor = SVR(
            kernel=str(model_cfg.get("kernel", "rbf")),
            C=float(model_cfg.get("C", 10.0)),
            epsilon=float(model_cfg.get("epsilon", 0.1)),
            gamma=model_cfg.get("gamma", "scale"),
        )
    elif model_type in {"random_forest", "rf"}:
        regressor = RandomForestRegressor(
            n_estimators=int(model_cfg.get("n_estimators", 200)),
            max_depth=model_cfg.get("max_depth", 20),
            random_state=seed,
            n_jobs=-1,
        )
    else:
        raise ValueError(f"Unsupported baseline model type: {model_type}")

    steps.append(("regressor", regressor))
    return Pipeline(steps)


def run_baseline(config: dict[str, Any], max_train: int | None = None) -> dict[str, Any]:
    """Train classical baseline on train split, evaluate on val and test, and save JSON results."""
    root = get_project_root()
    seed = int(config.get("seed", 42))
    set_seed(seed)

    data_cfg = config["data"]
    splits_dir = resolve_path(data_cfg["splits_dir"], root=root)
    train_df = pd.read_csv(splits_dir / "train.csv")
    val_df = pd.read_csv(splits_dir / "val.csv")
    test_df = pd.read_csv(splits_dir / "test.csv")

    if max_train is not None and max_train > 0:
        train_df = train_df.head(max_train).copy()

    t0 = time.perf_counter()
    X_train, y_train = extract_features_for_split(train_df, config, root, desc="Train HOG/LBP")
    X_val, y_val = extract_features_for_split(val_df, config, root, desc="Val HOG/LBP")
    X_test, y_test = extract_features_for_split(test_df, config, root, desc="Test HOG/LBP")
    feat_time = time.perf_counter() - t0

    pipeline = build_regressor_pipeline(config)
    t_fit0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_time = time.perf_counter() - t_fit0

    val_pred = np.clip(pipeline.predict(X_val), 0.0, 116.0)
    test_pred = np.clip(pipeline.predict(X_test), 0.0, 116.0)

    val_metrics = compute_regression_metrics(y_val, val_pred)
    test_metrics = compute_regression_metrics(y_test, test_pred)
    subgroups = compute_subgroup_metrics(
        y_test,
        test_pred,
        genders=test_df["gender"].to_numpy(),
        races=test_df["race"].to_numpy(),
        age_bins=data_cfg.get("age_bins"),
        age_labels=data_cfg.get("age_bin_labels"),
    )

    out_cfg = config.get("output", {})
    results_file = resolve_path(out_cfg.get("results_file", "experiments/results/baseline.json"), root=root)
    model_path = resolve_path(out_cfg.get("model_path", "experiments/checkpoints/baseline_svr.joblib"), root=root)
    preds_csv = resolve_path(
        out_cfg.get("predictions_csv", "experiments/results/baseline_test_predictions.csv"),
        root=root,
    )

    results_file.parent.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    preds_csv.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, model_path)

    pred_df = test_df[["path", "age", "gender", "race", "age_group"]].copy()
    pred_df["y_pred"] = np.round(test_pred, 4)
    pred_df["abs_error"] = np.round(np.abs(y_test - test_pred), 4)
    pred_df.to_csv(preds_csv, index=False)

    payload: dict[str, Any] = {
        "model": config["model"],
        "features": config.get("features", {}),
        "image_size": int(data_cfg.get("image_size", 128)),
        "feature_dim": int(X_train.shape[1]),
        "num_train": int(len(train_df)),
        "num_val": int(len(val_df)),
        "num_test": int(len(test_df)),
        "feature_extraction_seconds": round(feat_time, 2),
        "fit_seconds": round(fit_time, 2),
        "val_metrics": {k: round(v, 4) for k, v in val_metrics.items()},
        "test_metrics": {k: round(v, 4) for k, v in test_metrics.items()},
        "test_subgroups": subgroups,
    }

    with results_file.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print(
        f"Baseline ({config['model']['type']}) complete | feat_dim={X_train.shape[1]} | "
        f"fit={fit_time:.1f}s\n"
        f"  Val  -> MAE={val_metrics['mae']:.3f}, RMSE={val_metrics['rmse']:.3f}, "
        f"CS@5={val_metrics['cs_5']:.2f}%, CS@10={val_metrics['cs_10']:.2f}%\n"
        f"  Test -> MAE={test_metrics['mae']:.3f}, RMSE={test_metrics['rmse']:.3f}, "
        f"CS@5={test_metrics['cs_5']:.2f}%, CS@10={test_metrics['cs_10']:.2f}%\n"
        f"  Saved -> {results_file}"
    )
    return payload


def main() -> None:
    """CLI entry point for training and evaluating the classical baseline."""
    parser = argparse.ArgumentParser(description="Train and evaluate HOG/LBP classical baseline.")
    parser.add_argument("--config", type=str, default="configs/baseline.yaml", help="Path to YAML config.")
    parser.add_argument("--max-train", type=int, default=None, help="Optional cap on training rows.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_baseline(cfg, max_train=args.max_train)


if __name__ == "__main__":
    main()

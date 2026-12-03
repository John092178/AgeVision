"""Evaluation metrics for facial age estimation."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from agedet.data.parse_utkface import GENDER_MAP, RACE_MAP
from agedet.data.splits import DEFAULT_AGE_BINS, DEFAULT_AGE_LABELS, assign_age_bin


def compute_mae(y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray) -> float:
    """Compute Mean Absolute Error (years)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size == 0 or yt.shape != yp.shape:
        raise ValueError(f"Invalid shapes for MAE: {yt.shape} vs {yp.shape}")
    return float(np.mean(np.abs(yt - yp)))


def compute_rmse(y_true: Sequence[float] | np.ndarray, y_pred: Sequence[float] | np.ndarray) -> float:
    """Compute Root Mean Squared Error (years)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size == 0 or yt.shape != yp.shape:
        raise ValueError(f"Invalid shapes for RMSE: {yt.shape} vs {yp.shape}")
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def compute_cumulative_score(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    threshold: float = 5.0,
) -> float:
    """Compute Cumulative Score ``CS@threshold`` as a percentage in ``[0, 100]``."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size == 0 or yt.shape != yp.shape:
        raise ValueError(f"Invalid shapes for CS@{threshold}: {yt.shape} vs {yp.shape}")
    return float(np.mean(np.abs(yt - yp) <= threshold) * 100.0)


def compute_regression_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    cs_thresholds: Iterable[int] = (5, 10),
) -> dict[str, float]:
    """Compute MAE, RMSE, and Cumulative Scores (percentage 0-100)."""
    metrics: dict[str, float] = {
        "mae": compute_mae(y_true, y_pred),
        "rmse": compute_rmse(y_true, y_pred),
    }
    for k in cs_thresholds:
        metrics[f"cs_{int(k)}"] = compute_cumulative_score(y_true, y_pred, threshold=float(k))
    return metrics


def compute_subgroup_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    genders: Sequence[int] | np.ndarray | None = None,
    races: Sequence[int] | np.ndarray | None = None,
    age_bins: list[list[int]] | None = None,
    age_labels: list[str] | None = None,
) -> dict[str, dict[str, dict[str, float | int]]]:
    """Compute MAE, RMSE, CS@5, CS@10, and count broken down by age group, gender, and race."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    bins = age_bins or DEFAULT_AGE_BINS
    labels = age_labels or DEFAULT_AGE_LABELS

    df = pd.DataFrame({"y_true": yt, "y_pred": yp})
    df["age_group"] = [assign_age_bin(a, age_bins=bins, age_labels=labels)[1] for a in yt]

    def _summarize(group_df: pd.DataFrame) -> dict[str, float | int]:
        m = compute_regression_metrics(group_df["y_true"].to_numpy(), group_df["y_pred"].to_numpy())
        return {
            "count": int(len(group_df)),
            "mae": round(m["mae"], 4),
            "rmse": round(m["rmse"], 4),
            "cs_5": round(m["cs_5"], 2),
            "cs_10": round(m["cs_10"], 2),
        }

    result: dict[str, dict[str, dict[str, float | int]]] = {"age_group": {}}
    for label in labels:
        sub = df[df["age_group"] == label]
        if not sub.empty:
            result["age_group"][label] = _summarize(sub)

    if genders is not None:
        df["gender"] = [GENDER_MAP.get(int(g), str(g)) for g in genders]
        result["gender"] = {}
        for g_label in GENDER_MAP.values():
            sub = df[df["gender"] == g_label]
            if not sub.empty:
                result["gender"][g_label] = _summarize(sub)

    if races is not None:
        df["race"] = [RACE_MAP.get(int(r), str(r)) for r in races]
        result["race"] = {}
        for r_label in RACE_MAP.values():
            sub = df[df["race"] == r_label]
            if not sub.empty:
                result["race"][r_label] = _summarize(sub)

    return result

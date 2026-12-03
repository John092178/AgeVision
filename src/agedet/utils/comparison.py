"""Build the cross-model comparison table and figures from evaluation artefacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agedet.models.cnn import AgeEstimatorCNN
from agedet.utils.config import get_project_root, resolve_path

AGE_GROUPS = ["0-10", "11-20", "21-30", "31-40", "41-50", "51-60", "60+"]
AGE_COLUMNS = [
    "age_0_10",
    "age_11_20",
    "age_21_30",
    "age_31_40",
    "age_41_50",
    "age_51_60",
    "age_60plus",
]
GENDERS = ["Male", "Female"]
RACES = ["White", "Black", "Asian", "Indian", "Others"]

RUNS: list[dict[str, Any]] = [
    {
        "key": "baseline",
        "label": "HOG+SVR (baseline)",
        "eval_json": "experiments/results/baseline.json",
        "history_csv": None,
        "kind": "baseline",
        "color": "#6c757d",
    },
    {
        "key": "resnet50_regression",
        "label": "ResNet50 regression",
        "eval_json": "experiments/results/resnet50_regression_eval.json",
        "history_csv": "experiments/logs/resnet50_regression_history.csv",
        "kind": "cnn",
        "backbone": "resnet50",
        "head_type": "regression",
        "color": "#1f77b4",
    },
    {
        "key": "resnet50_dex",
        "label": "ResNet50 DEX",
        "eval_json": "experiments/results/resnet50_dex_eval.json",
        "history_csv": "experiments/results/resnet50_dex_history.csv",
        "kind": "cnn",
        "backbone": "resnet50",
        "head_type": "dex",
        "color": "#ff7f0e",
    },
    {
        "key": "efficientnet_b0_dex",
        "label": "EfficientNet-B0 DEX",
        "eval_json": "experiments/results/efficientnet_b0_dex_eval.json",
        "history_csv": "experiments/results/efficientnet_b0_dex_history.csv",
        "kind": "cnn",
        "backbone": "efficientnet_b0",
        "head_type": "dex",
        "color": "#2ca02c",
    },
]


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _eval_metrics(payload: dict[str, Any]) -> dict[str, float]:
    return payload["metrics"] if "metrics" in payload else payload["test_metrics"]


def _eval_subgroups(payload: dict[str, Any]) -> dict[str, Any]:
    return payload["subgroups"] if "subgroups" in payload else payload["test_subgroups"]


def _count_cnn_parameters(backbone: str, head_type: str) -> int:
    model = AgeEstimatorCNN(backbone=backbone, pretrained=False, head_type=head_type)
    return int(sum(parameter.numel() for parameter in model.parameters()))


def _count_baseline_parameters(path: Path) -> int:
    """Count fitted floating-point arrays in the HOG+LBP/PCA/SVR pipeline.

    This includes SVR support vectors, so it is a storage/complexity count rather
    than a neural-network trainable-weight count.
    """
    import joblib

    pipeline = joblib.load(path)
    total = 0
    for step in pipeline.named_steps.values():
        for name, value in vars(step).items():
            if name.startswith("_"):
                continue
            if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.floating):
                total += int(value.size)
    return total


def _history_stats(path: Path | None) -> tuple[float | None, int, int | None]:
    if path is None or not path.is_file():
        return None, 1, None
    history = pd.read_csv(path)
    avg_seconds = float(history["seconds"].mean())
    epochs = int(len(history))
    best_epoch = int(history.loc[history["val_mae"].idxmin(), "epoch"])
    return avg_seconds, epochs, best_epoch


def build_table(root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for spec in RUNS:
        eval_path = resolve_path(spec["eval_json"], root=root)
        payload = _load_json(eval_path)
        metrics = _eval_metrics(payload)
        subgroups = _eval_subgroups(payload)

        history_path = (
            resolve_path(spec["history_csv"], root=root) if spec["history_csv"] else None
        )
        avg_seconds, epochs, best_epoch = _history_stats(history_path)

        if spec["kind"] == "baseline":
            num_parameters = _count_baseline_parameters(
                resolve_path("experiments/checkpoints/baseline_svr.joblib", root=root)
            )
            params_note = (
                "Stored floating-point PCA/SVR values incl. support vectors; "
                "not directly comparable to neural weights."
            )
            total_fit_seconds = float(payload.get("feature_extraction_seconds", 0.0)) + float(
                payload.get("fit_seconds", 0.0)
            )
            avg_seconds = total_fit_seconds if total_fit_seconds > 0 else None
            epochs = 1
            best_epoch = None
            timing_note = (
                "Single fit: 219.97 s HOG/LBP extraction + 134.33 s SVR fit."
            )
        else:
            num_parameters = _count_cnn_parameters(spec["backbone"], spec["head_type"])
            params_note = "Trainable neural-network parameters."
            timing_note = "Mean wall-clock seconds per training epoch."

        row: dict[str, Any] = {
            "model": spec["label"],
            "test_mae": round(float(metrics["mae"]), 4),
            "test_rmse": round(float(metrics["rmse"]), 4),
            "cs_5": round(float(metrics["cs_5"]), 4),
            "cs_10": round(float(metrics["cs_10"]), 4),
            "num_parameters": num_parameters,
            "avg_seconds_per_epoch": (
                round(avg_seconds, 4) if avg_seconds is not None else None
            ),
            "epochs": epochs,
            "best_epoch": best_epoch,
            "params_note": params_note,
            "timing_note": timing_note,
        }
        for column, label in zip(AGE_COLUMNS, AGE_GROUPS):
            row[column] = round(float(subgroups["age_group"][label]["mae"]), 4)
        row["gender_male"] = round(float(subgroups["gender"]["Male"]["mae"]), 4)
        row["gender_female"] = round(float(subgroups["gender"]["Female"]["mae"]), 4)
        for column, label in zip(
            ["race_white", "race_black", "race_asian", "race_indian", "race_others"],
            RACES,
        ):
            row[column] = round(float(subgroups["race"][label]["mae"]), 4)
        rows.append(row)

    columns = [
        "model",
        "test_mae",
        "test_rmse",
        "cs_5",
        "cs_10",
        *AGE_COLUMNS,
        "gender_male",
        "gender_female",
        "race_white",
        "race_black",
        "race_asian",
        "race_indian",
        "race_others",
        "num_parameters",
        "avg_seconds_per_epoch",
        "epochs",
        "best_epoch",
        "params_note",
        "timing_note",
    ]
    frame = pd.DataFrame(rows, columns=columns)
    frame["best_epoch"] = frame["best_epoch"].astype("Int64")
    return frame


def _format_params(value: float) -> str:
    return f"{value / 1_000_000:.2f}M"


def _format_seconds(value: float | None) -> str:
    return "—" if value is None or pd.isna(value) else f"{value:.1f}"


def _draw_table(ax: plt.Axes, cell_text: list[list[str]], col_labels: list[str], title: str,
                col_widths: list[float] | None = None, font_size: float = 8.5) -> None:
    ax.axis("off")
    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
        colWidths=col_widths,
        bbox=[0.0, 0.02, 1.0, 0.82],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1.0, 1.35)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if row == 0:
            cell.set_facecolor("#34495e")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f4f6f8")
        if col == 0 and row > 0:
            cell.set_text_props(ha="left")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)


def save_table_figure(frame: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = frame["model"].tolist()

    overall = [
        [
            label,
            _format_params(params),
            _format_seconds(seconds),
            f"{mae:.4f}",
            f"{rmse:.4f}",
            f"{cs5:.2f}%",
            f"{cs10:.2f}%",
            "—" if pd.isna(best) else str(int(best)),
        ]
        for label, params, seconds, mae, rmse, cs5, cs10, best in zip(
            labels,
            frame["num_parameters"],
            frame["avg_seconds_per_epoch"],
            frame["test_mae"],
            frame["test_rmse"],
            frame["cs_5"],
            frame["cs_10"],
            frame["best_epoch"],
        )
    ]
    age = [[label, *[f"{value:.2f}" for value in row]] for label, row in zip(labels, frame[AGE_COLUMNS].to_numpy())]
    gender = [[label, *[f"{value:.2f}" for value in row]] for label, row in zip(labels, frame[["gender_male", "gender_female"]].to_numpy())]
    race = [[label, *[f"{value:.2f}" for value in row]] for label, row in zip(labels, frame[["race_white", "race_black", "race_asian", "race_indian", "race_others"]].to_numpy())]

    fig = plt.figure(figsize=(18, 9))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.0], hspace=0.30, wspace=0.16)
    ax_overall = fig.add_subplot(grid[0, 0])
    ax_age = fig.add_subplot(grid[0, 1])
    ax_gender = fig.add_subplot(grid[1, 0])
    ax_race = fig.add_subplot(grid[1, 1])

    _draw_table(
        ax_overall,
        overall,
        ["Model", "Params", "s/epoch", "MAE", "RMSE", "CS@5", "CS@10", "Best ep."],
        "Overall test metrics (n = 3,556)",
        col_widths=[0.30, 0.11, 0.10, 0.10, 0.10, 0.10, 0.10, 0.09],
        font_size=9,
    )
    _draw_table(
        ax_age,
        age,
        ["Model", *AGE_GROUPS],
        "MAE by age group (years)",
        col_widths=[0.30, *[0.10] * 7],
        font_size=8.5,
    )
    _draw_table(
        ax_gender,
        gender,
        ["Model", "Male", "Female"],
        "MAE by gender (years)",
        col_widths=[0.55, 0.22, 0.23],
        font_size=9,
    )
    _draw_table(
        ax_race,
        race,
        ["Model", *RACES],
        "MAE by race (years)",
        col_widths=[0.34, *[0.13] * 5],
        font_size=8.5,
    )

    fig.suptitle(
        "AgeVision: all-model test comparison",
        fontsize=17,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        "Every result is from a single seed; small differences may be noise. "
        "Run 1 (ResNet50 regression) stopped at epoch 22. "
        "Baseline params count stored PCA/SVR floating-point values incl. support vectors, "
        "not neural weights; baseline timing is a single fit.",
        ha="center",
        fontsize=8.5,
        color="#444444",
        wrap=True,
    )
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_age_bar_chart(frame: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cnn_runs = [spec for spec in RUNS if spec["kind"] == "cnn"]
    subset = frame[frame["model"].isin([spec["label"] for spec in cnn_runs])]

    x = np.arange(len(AGE_GROUPS))
    width = 0.26
    fig, ax = plt.subplots(figsize=(11, 6))
    for index, spec in enumerate(cnn_runs):
        row = subset[subset["model"] == spec["label"]].iloc[0]
        values = [float(row[column]) for column in AGE_COLUMNS]
        bars = ax.bar(
            x + (index - 1) * width,
            values,
            width,
            label=spec["label"],
            color=spec["color"],
            edgecolor="white",
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.08,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(AGE_GROUPS)
    ax.set_xlabel("Age group")
    ax.set_ylabel("Test MAE (years)")
    ax.set_title("MAE by age group — three CNN runs", fontsize=14, fontweight="bold")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    cnn_max = float(subset[AGE_COLUMNS].to_numpy().max())
    ax.set_ylim(0, cnn_max * 1.25)
    fig.text(
        0.5,
        0.01,
        "Single seed; small differences may be noise. ResNet50 regression stopped at epoch 22.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build all-model comparison artifacts.")
    parser.add_argument(
        "--csv",
        type=str,
        default="experiments/results/model_comparison.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--table",
        type=str,
        default="report/figures/model_comparison_table.png",
        help="Output comparison-table figure.",
    )
    parser.add_argument(
        "--bar",
        type=str,
        default="report/figures/mae_by_age_group_cnn.png",
        help="Output age-group MAE bar chart.",
    )
    args = parser.parse_args()

    root = get_project_root()
    frame = build_table(root)
    csv_path = resolve_path(args.csv, root=root)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    save_table_figure(frame, resolve_path(args.table, root=root))
    save_age_bar_chart(frame, resolve_path(args.bar, root=root))

    display = frame[
        [
            "model",
            "test_mae",
            "test_rmse",
            "cs_5",
            "cs_10",
            "num_parameters",
            "avg_seconds_per_epoch",
            "epochs",
            "best_epoch",
            *AGE_COLUMNS,
            "gender_male",
            "gender_female",
            "race_white",
            "race_black",
            "race_asian",
            "race_indian",
            "race_others",
        ]
    ]
    print(display.to_string(index=False))
    print(f"\nSaved CSV -> {csv_path}")
    print(f"Saved table -> {resolve_path(args.table, root=root)}")
    print(f"Saved bar chart -> {resolve_path(args.bar, root=root)}")


if __name__ == "__main__":
    main()

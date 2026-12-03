"""Stratified 70/15/15 train/val/test splitting by age bins."""

from __future__ import annotations

import argparse
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from agedet.utils.config import get_project_root, load_config, resolve_path
from agedet.utils.seed import set_seed

DEFAULT_AGE_BINS: list[list[int]] = [
    [0, 10],
    [11, 20],
    [21, 30],
    [31, 40],
    [41, 50],
    [51, 60],
    [61, 116],
]
DEFAULT_AGE_LABELS: list[str] = ["0-10", "11-20", "21-30", "31-40", "41-50", "51-60", "60+"]


def assign_age_bin(
    age: float,
    age_bins: list[list[int]] | None = None,
    age_labels: list[str] | None = None,
) -> tuple[int, str]:
    """Map numeric ``age`` to ``(bin_index, bin_label)``."""
    bins = age_bins or DEFAULT_AGE_BINS
    labels = age_labels or DEFAULT_AGE_LABELS
    if len(bins) != len(labels):
        raise ValueError("age_bins and age_bin_labels must have equal length.")

    age_int = int(round(age))
    for idx, (low, high) in enumerate(bins):
        if low <= age_int <= high:
            return idx, labels[idx]

    if age_int < bins[0][0]:
        return 0, labels[0]
    return len(bins) - 1, labels[-1]


def create_splits(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create disjoint stratified train/val/test CSV splits and save to ``data.splits_dir``."""
    root = get_project_root()
    seed = int(config.get("seed", 42))
    set_seed(seed)

    data_cfg = config["data"]
    manifest_csv = resolve_path(data_cfg["processed_manifest_csv"], root=root)
    splits_dir = resolve_path(data_cfg["splits_dir"], root=root)
    ratios = [float(x) for x in data_cfg.get("split_ratios", [0.70, 0.15, 0.15])]
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"split_ratios must sum to 1.0, got {ratios}")

    age_bins = data_cfg.get("age_bins", DEFAULT_AGE_BINS)
    age_labels = data_cfg.get("age_bin_labels", DEFAULT_AGE_LABELS)

    if not manifest_csv.is_file():
        raise FileNotFoundError(f"Processed manifest CSV not found: {manifest_csv}")

    df = pd.read_csv(manifest_csv)
    if df.empty:
        raise ValueError(f"Processed manifest is empty: {manifest_csv}")

    mapped = [assign_age_bin(a, age_bins=age_bins, age_labels=age_labels) for a in df["age"]]
    df["age_bin"] = [m[0] for m in mapped]
    df["age_group"] = [m[1] for m in mapped]

    train_ratio, val_ratio, test_ratio = ratios
    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        stratify=df["age_bin"],
        random_state=seed,
    )

    relative_test = test_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        stratify=temp_df["age_bin"],
        random_state=seed,
    )

    train_paths = set(train_df["path"])
    val_paths = set(val_df["path"])
    test_paths = set(test_df["path"])
    assert train_paths.isdisjoint(val_paths), "Overlap between train and val splits!"
    assert train_paths.isdisjoint(test_paths), "Overlap between train and test splits!"
    assert val_paths.isdisjoint(test_paths), "Overlap between val and test splits!"
    assert len(train_df) + len(val_df) + len(test_df) == len(df)

    splits_dir.mkdir(parents=True, exist_ok=True)
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)

    print(
        f"Saved stratified splits to {splits_dir}:\n"
        f"  train: {len(train_df)} ({len(train_df)/len(df):.2%})\n"
        f"  val:   {len(val_df)} ({len(val_df)/len(df):.2%})\n"
        f"  test:  {len(test_df)} ({len(test_df)/len(df):.2%})"
    )
    return train_df, val_df, test_df


def main() -> None:
    """CLI entry point for generating dataset splits."""
    parser = argparse.ArgumentParser(description="Create stratified train/val/test CSV splits.")
    parser.add_argument("--config", type=str, default="configs/data.yaml", help="Path to YAML config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    create_splits(cfg)


if __name__ == "__main__":
    main()

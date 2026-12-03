"""Parse UTKFace image filenames into a structured metadata CSV."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from agedet.utils.config import get_project_root, load_config, resolve_path

logger = logging.getLogger(__name__)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
GENDER_MAP = {0: "Male", 1: "Female"}
RACE_MAP = {0: "White", 1: "Black", 2: "Asian", 3: "Indian", 4: "Others"}


def parse_filename(
    file_path: Path,
    age_min: int = 0,
    age_max: int = 116,
) -> tuple[int, int, int] | None:
    """Extract ``(age, gender, race)`` from a UTKFace filename, or return ``None``."""
    parts = file_path.name.split("_")
    if len(parts) < 4:
        return None

    try:
        age = int(parts[0])
        gender = int(parts[1])
        race = int(parts[2])
    except ValueError:
        return None

    if not (age_min <= age <= age_max):
        return None
    if gender not in GENDER_MAP:
        return None
    if race not in RACE_MAP:
        return None

    return age, gender, race


def parse_utkface_directory(config: dict[str, Any]) -> pd.DataFrame:
    """Scan ``data.raw_dir``, parse valid UTKFace filenames, and save metadata CSV."""
    root = get_project_root()
    data_cfg = config["data"]
    raw_dir = resolve_path(data_cfg["raw_dir"], root=root)
    output_csv = resolve_path(data_cfg["metadata_csv"], root=root)
    age_min = int(data_cfg.get("age_min", 0))
    age_max = int(data_cfg.get("age_max", 116))

    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw UTKFace directory not found: {raw_dir}")

    records: list[dict[str, Any]] = []
    skipped: list[str] = []

    image_files = sorted(
        p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    )
    for img_path in image_files:
        parsed = parse_filename(img_path, age_min=age_min, age_max=age_max)
        if parsed is None:
            skipped.append(img_path.name)
            logger.warning("Skipping malformed filename: %s", img_path.name)
            continue

        age, gender, race = parsed
        rel_path = img_path.resolve().relative_to(root).as_posix()
        records.append(
            {
                "path": rel_path,
                "age": age,
                "gender": gender,
                "race": race,
            }
        )

    df = pd.DataFrame(records, columns=["path", "age", "gender", "race"])
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    print(f"Parsed {len(df)} valid UTKFace images -> {output_csv}")
    if skipped:
        print(f"Skipped {len(skipped)} malformed filenames (logged).")
    return df


def main() -> None:
    """CLI entry point for UTKFace filename parsing."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Parse UTKFace filenames into CSV.")
    parser.add_argument("--config", type=str, default="configs/data.yaml", help="Path to YAML config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    parse_utkface_directory(cfg)


if __name__ == "__main__":
    main()

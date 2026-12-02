"""YAML configuration loader and path resolution helpers."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Return the repository root directory containing ``src/`` and ``configs/``."""
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "configs").is_dir():
        return candidate
    return Path.cwd().resolve()


def resolve_path(path: str | Path, root: Path | None = None) -> Path:
    """Resolve a path relative to the project root if it is not already absolute."""
    path_obj = Path(path)
    if path_obj.is_absolute():
        return path_obj
    base = root if root is not None else get_project_root()
    return (base / path_obj).resolve()


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file, optionally merging a ``base_config``."""
    resolved = resolve_path(config_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Configuration root must be a mapping in {resolved}")

    base_ref = data.pop("base_config", None)
    if base_ref is not None:
        base_cfg = load_config(base_ref)
        data = _deep_merge(base_cfg, data)

    return data


def save_config(config: dict[str, Any], output_path: str | Path) -> None:
    """Persist a configuration dictionary to a YAML file."""
    resolved = resolve_path(output_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)

"""Unit tests for configuration loading and path resolution."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from agedet.utils.config import get_project_root, load_config, resolve_path, save_config


def test_resolve_path_relative_and_absolute(tmp_path) -> None:
    assert resolve_path(tmp_path / "x") == tmp_path / "x"
    assert resolve_path("a/b.txt", root=tmp_path) == (tmp_path / "a" / "b.txt").resolve()


def test_get_project_root_contains_configs() -> None:
    root = get_project_root()
    assert (root / "configs").is_dir()


def test_load_config_merges_base_config(tmp_path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text(
        yaml.safe_dump({"seed": 1, "training": {"epochs": 5, "lr": 0.1}, "model": {"backbone": "resnet18"}}),
        encoding="utf-8",
    )
    override = tmp_path / "override.yaml"
    override.write_text(
        yaml.safe_dump({"base_config": str(base), "training": {"epochs": 10}}),
        encoding="utf-8",
    )

    config = load_config(override)
    assert config["seed"] == 1
    assert config["training"] == {"epochs": 10, "lr": 0.1}
    assert config["model"]["backbone"] == "resnet18"


def test_save_config_roundtrip(tmp_path) -> None:
    path = tmp_path / "nested" / "config.yaml"
    save_config({"a": 1, "b": {"c": [1, 2]}}, path)
    assert load_config(path) == {"a": 1, "b": {"c": [1, 2]}}


def test_load_config_errors(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")

    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(invalid)


def test_resolve_path_returns_path_object() -> None:
    assert isinstance(resolve_path("configs/resnet50.yaml"), Path)

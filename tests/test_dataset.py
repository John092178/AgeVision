"""Unit tests for dataset loading and UTKFace parsing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from agedet.data.dataset import UTKFaceDataset
from agedet.data.splits import assign_age_bin


def _make_dataset(tmp_path, rows: list[dict], with_age_bin: bool = True) -> UTKFaceDataset:
    paths = []
    for index, row in enumerate(rows):
        img_path = tmp_path / f"face_{index}.png"
        Image.fromarray(np.full((16, 20, 3), 128, dtype=np.uint8)).save(img_path)
        paths.append(str(img_path))

    frame = pd.DataFrame(rows)
    frame.insert(0, "path", paths)
    if not with_age_bin and "age_bin" in frame.columns:
        frame = frame.drop(columns=["age_bin"])
    csv_path = tmp_path / "split.csv"
    frame.to_csv(csv_path, index=False)
    return UTKFaceDataset(csv_path, root=tmp_path)


def test_dataset_length_and_item_shapes(tmp_path) -> None:
    dataset = _make_dataset(
        tmp_path,
        [
            {"age": 12, "age_bin": 1},
            {"age": 45, "age_bin": 4},
        ],
    )
    assert len(dataset) == 2

    image, age, age_bin = dataset[0]
    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, 16, 20)
    assert image.dtype == torch.float32
    assert float(age) == pytest.approx(12.0)
    assert int(age_bin) == 1


def test_dataset_derives_missing_age_bin(tmp_path) -> None:
    dataset = _make_dataset(tmp_path, [{"age": 65}], with_age_bin=False)
    _, _, age_bin = dataset[0]
    assert int(age_bin) == assign_age_bin(65)[0]


def test_dataset_applies_transform_and_metadata(tmp_path) -> None:
    dataset = _make_dataset(tmp_path, [{"age": 30, "age_bin": 3}])
    seen: dict[str, object] = {}

    def transform(image: Image.Image) -> torch.Tensor:
        seen["mode"] = image.mode
        seen["size"] = image.size
        return torch.zeros(3, 8, 8)

    dataset.transform = transform
    image, age, _ = dataset[0]
    assert seen["mode"] == "RGB"
    assert seen["size"] == (20, 16)
    assert image.shape == (3, 8, 8)
    assert float(age) == pytest.approx(30.0)
    assert dataset.get_metadata(0)["age"] == 30


def test_dataset_max_samples(tmp_path) -> None:
    _make_dataset(
        tmp_path,
        [{"age": 10, "age_bin": 0}, {"age": 20, "age_bin": 1}, {"age": 30, "age_bin": 2}],
    )
    limited = UTKFaceDataset(tmp_path / "split.csv", max_samples=2, root=tmp_path)
    assert len(limited) == 2


def test_dataset_missing_csv_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        UTKFaceDataset(tmp_path / "missing.csv", root=tmp_path)

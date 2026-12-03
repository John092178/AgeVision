"""Unit tests for training callbacks (early stopping, checkpoints, CSV logging)."""

from __future__ import annotations

import csv

import pytest
import torch

from agedet.training.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint


def test_early_stopping_min_mode_and_state() -> None:
    stopper = EarlyStopping(patience=2, min_delta=0.1, mode="min")
    assert stopper.step(5.0) is True
    assert stopper.step(5.05) is False
    assert stopper.should_stop is False
    assert stopper.step(6.0) is False
    assert stopper.should_stop is True

    state = stopper.state_dict()
    restored = EarlyStopping(patience=2, min_delta=0.1, mode="min")
    restored.load_state_dict(state)
    assert restored.best_value == 5.0
    assert restored.counter == stopper.counter
    assert restored.should_stop is True


def test_early_stopping_max_mode_and_invalid_mode() -> None:
    stopper = EarlyStopping(patience=1, mode="max")
    assert stopper.step(0.5) is True
    assert stopper.step(0.4) is False
    assert stopper.should_stop is True
    with pytest.raises(ValueError):
        EarlyStopping(mode="average")


def test_model_checkpoint_saves_best_and_state(tmp_path) -> None:
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    path = tmp_path / "nested" / "best.pt"
    checkpoint = ModelCheckpoint(path, mode="min")

    assert checkpoint.step(1.0, model, optimizer, epoch=1, metrics={"mae": 1.0}, config={})
    assert not checkpoint.step(2.0, model, optimizer, epoch=2, metrics={"mae": 2.0}, config={})
    assert checkpoint.step(0.5, model, optimizer, epoch=3, metrics={"mae": 0.5}, config={"a": 1})

    assert path.is_file()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["epoch"] == 3
    assert payload["best_metric"] == 0.5
    assert payload["config"] == {"a": 1}

    restored = ModelCheckpoint(path, mode="min")
    restored.load_state_dict(checkpoint.state_dict())
    assert restored.best_epoch == 3
    assert restored.best_value == 0.5


def test_csv_logger_write_and_append(tmp_path) -> None:
    path = tmp_path / "history.csv"
    fields = ["epoch", "train_loss", "val_mae"]

    logger = CSVLogger(path, fields)
    logger.log({"epoch": 1, "train_loss": 0.5, "val_mae": 4.0})
    logger.log({"epoch": 2, "train_loss": 0.4, "val_mae": 3.5})

    appending = CSVLogger(path, fields, append=True)
    appending.log({"epoch": 3, "train_loss": 0.3, "val_mae": 3.0})

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["epoch"] for row in rows] == ["1", "2", "3"]
    assert rows[-1]["val_mae"] == "3.0"

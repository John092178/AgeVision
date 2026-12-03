"""Training callbacks for early stopping, checkpointing, and CSV logging."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch


class EarlyStopping:
    """Stop training when a monitored metric stops improving."""

    def __init__(self, patience: int = 6, min_delta: float = 0.0, mode: str = "min") -> None:
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode.lower()
        if self.mode not in {"min", "max"}:
            raise ValueError(f"Unsupported mode: {mode}")

        self.best_value: float | None = None
        self.counter = 0
        self.should_stop = False

    def is_improvement(self, value: float) -> bool:
        if self.best_value is None:
            return True
        if self.mode == "min":
            return value < (self.best_value - self.min_delta)
        return value > (self.best_value + self.min_delta)

    def step(self, value: float) -> bool:
        """Update state with latest metric value; return ``True`` if improved."""
        if self.is_improvement(value):
            self.best_value = float(value)
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False

    def state_dict(self) -> dict[str, Any]:
        """Return serializable early-stopping state for checkpoint resume."""
        return {
            "best_value": self.best_value,
            "counter": self.counter,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore early-stopping state from a checkpoint."""
        self.best_value = state.get("best_value")
        self.counter = int(state.get("counter", 0))
        self.should_stop = bool(state.get("should_stop", False))


class ModelCheckpoint:
    """Save best model checkpoint according to a monitored metric."""

    def __init__(self, filepath: Path, mode: str = "min") -> None:
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self.mode = mode.lower()
        self.best_value: float | None = None
        self.best_epoch: int | None = None

    def state_dict(self) -> dict[str, Any]:
        """Return serializable checkpoint-tracker state for resume."""
        return {"best_value": self.best_value, "best_epoch": self.best_epoch}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore checkpoint-tracker state from a checkpoint."""
        self.best_value = state.get("best_value")
        self.best_epoch = state.get("best_epoch")

    def step(
        self,
        value: float,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: dict[str, float],
        config: dict[str, Any],
    ) -> bool:
        """Save checkpoint if ``value`` is a new best; return ``True`` if saved."""
        improved = (
            self.best_value is None
            or (self.mode == "min" and value < self.best_value)
            or (self.mode == "max" and value > self.best_value)
        )
        if not improved:
            return False

        self.best_value = float(value)
        self.best_epoch = int(epoch)
        torch.save(
            {
                "epoch": int(epoch),
                "best_epoch": self.best_epoch,
                "best_metric": self.best_value,
                "metrics": metrics,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
            },
            self.filepath,
        )
        return True


class CSVLogger:
    """Append per-epoch training and validation metrics to a CSV file."""

    def __init__(self, filepath: Path, fieldnames: list[str], append: bool = False) -> None:
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = fieldnames
        has_rows = append and self.filepath.is_file() and self.filepath.stat().st_size > 0
        mode = "a" if has_rows else "w"
        with self.filepath.open(mode, newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fieldnames)
            if not has_rows:
                writer.writeheader()

    def log(self, row: dict[str, Any]) -> None:
        with self.filepath.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fieldnames)
            writer.writerow({k: row.get(k, "") for k in self.fieldnames})

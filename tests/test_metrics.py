"""Unit tests for evaluation metrics (MAE, RMSE, CS@5)."""

from __future__ import annotations

import numpy as np
import pytest

from agedet.utils.metrics import (
    compute_cumulative_score,
    compute_mae,
    compute_regression_metrics,
    compute_rmse,
    compute_subgroup_metrics,
)


def test_mae_and_rmse_known_values() -> None:
    y_true = [10.0, 20.0, 30.0]
    y_pred = [12.0, 18.0, 30.0]
    assert compute_mae(y_true, y_pred) == pytest.approx(4.0 / 3.0)
    assert compute_rmse(y_true, y_pred) == pytest.approx(np.sqrt(8.0 / 3.0))


def test_cumulative_score_is_percentage() -> None:
    y_true = [10.0, 20.0, 30.0]
    y_pred = [12.0, 25.0, 36.0]  # errors 2, 5, 6
    assert compute_cumulative_score(y_true, y_pred, threshold=5.0) == pytest.approx(
        200.0 / 3.0
    )
    assert compute_cumulative_score(y_true, y_pred, threshold=10.0) == pytest.approx(100.0)


def test_regression_metrics_keys() -> None:
    metrics = compute_regression_metrics([1, 2, 3], [1, 2, 10])
    assert set(metrics) == {"mae", "rmse", "cs_5", "cs_10"}
    assert metrics["cs_5"] == pytest.approx(200.0 / 3.0)


@pytest.mark.parametrize("fn", [compute_mae, compute_rmse, compute_cumulative_score])
def test_metrics_reject_bad_shapes(fn) -> None:
    with pytest.raises(ValueError):
        fn([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        fn([], [])


def test_subgroup_metrics_counts_and_keys() -> None:
    y_true = [5.0, 15.0, 25.0, 55.0, 65.0]
    y_pred = [6.0, 15.0, 27.0, 55.0, 70.0]
    genders = [1, 0, 1, 0, 1]
    races = [0, 1, 2, 3, 4]

    result = compute_subgroup_metrics(y_true, y_pred, genders=genders, races=races)

    assert set(result) == {"age_group", "gender", "race"}
    assert result["age_group"]["0-10"]["count"] == 1
    assert result["age_group"]["60+"]["count"] == 1
    assert result["gender"]["Male"]["count"] == 2
    assert result["gender"]["Female"]["count"] == 3
    assert sum(v["count"] for v in result["race"].values()) == 5
    assert result["race"]["Others"]["count"] == 1
    assert result["gender"]["Female"]["mae"] == pytest.approx(8.0 / 3.0, abs=1e-4)

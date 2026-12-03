"""Unit tests for age-bin assignment and split stratification helpers."""

from __future__ import annotations

import pytest

from agedet.data.splits import DEFAULT_AGE_BINS, DEFAULT_AGE_LABELS, assign_age_bin


@pytest.mark.parametrize(
    ("age", "expected_index", "expected_label"),
    [
        (0, 0, "0-10"),
        (10.4, 0, "0-10"),
        (10.6, 1, "11-20"),
        (20, 1, "11-20"),
        (30, 2, "21-30"),
        (50, 4, "41-50"),
        (60, 5, "51-60"),
        (61, 6, "60+"),
        (116, 6, "60+"),
        (150, 6, "60+"),
    ],
)
def test_assign_age_bin(age: float, expected_index: int, expected_label: str) -> None:
    index, label = assign_age_bin(age)
    assert (index, label) == (expected_index, expected_label)


def test_assign_age_bin_custom_bins() -> None:
    bins = [[0, 17], [18, 200]]
    labels = ["minor", "adult"]
    assert assign_age_bin(5, age_bins=bins, age_labels=labels) == (0, "minor")
    assert assign_age_bin(40, age_bins=bins, age_labels=labels) == (1, "adult")


def test_default_bins_cover_utkface_range() -> None:
    assert DEFAULT_AGE_BINS[0][0] == 0
    assert DEFAULT_AGE_BINS[-1][1] >= 116
    assert len(DEFAULT_AGE_BINS) == len(DEFAULT_AGE_LABELS)
    with pytest.raises(ValueError):
        assign_age_bin(20, age_bins=[[0, 10]], age_labels=["a", "b"])

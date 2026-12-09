"""Independent examples for the approved elapsed-time tail rule."""
import pandas as pd
import pytest

from production.label_tail import extend_extreme_labels


@pytest.mark.parametrize("sign", [-1, 1])
def test_picture_example_inclusive_cutoff(sign):
    index = pd.date_range("2026-01-05 15:26", "2026-01-05 15:46", freq="min")
    original = pd.Series([2 * sign] * 2 + [sign] * 18 + [0], index=index)
    expected = pd.Series([2 * sign] * 5 + [sign] * 15 + [0], index=index)
    pd.testing.assert_series_equal(extend_extreme_labels(original), expected)
    assert original.iloc[2] == sign


@pytest.mark.parametrize("duration,changed", [(14, 0), (15, 1), (16, 2)])
def test_exact_elapsed_boundary(duration, changed):
    index = pd.date_range("2026-01-05 10:00", periods=duration + 2, freq="min")
    values = pd.Series([2] + [1] * (duration + 1), index=index)
    assert extend_extreme_labels(values).ne(values).sum() == changed


def test_sparse_records_use_clock_not_row_count():
    index = pd.to_datetime(["2026-01-05 15:20", "2026-01-05 15:21", "2026-01-05 15:30", "2026-01-05 15:44", "2026-01-05 15:45"])
    values = pd.Series([-2, -1, -1, -1, -1], index=index)
    assert extend_extreme_labels(values).tolist() == [-2, -2, -2, -1, -1]


@pytest.mark.parametrize("prefix", [[0], [-2], [2, 0], [2, -1], [99], [float("nan")]])
def test_only_immediate_same_sign_extreme_allows_extension(prefix):
    values = pd.Series(prefix + [1] * 30, index=pd.date_range("2026-01-05 10:00", periods=len(prefix) + 30, freq="min"))
    pd.testing.assert_series_equal(extend_extreme_labels(values), values)


def test_day_boundary_never_connects_runs():
    index = pd.DatetimeIndex([pd.Timestamp("2026-01-05 17:00"), *pd.date_range("2026-01-06 10:00", periods=30, freq="min")])
    values = pd.Series([2] + [1] * 30, index=index)
    pd.testing.assert_series_equal(extend_extreme_labels(values), values)

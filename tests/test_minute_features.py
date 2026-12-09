"""Independent mathematical examples, legacy regression, and timing checks."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from production.minute_features import FEATURE_COLUMNS, MinuteSettings, calculate_minute_features, filter_trading_hours
from tests.reference_tools.validate_minute_features import comparison_keys, legacy_minute_features
from tests.reference_tools.validate_reader import compare_frames

ROOT = Path(__file__).resolve().parents[1]


def trades(times=None, prices=None, quantities=None):
    if times is None:
        times = ["2026-01-05 10:20:01", "2026-01-05 10:20:02", "2026-01-05 10:21:01", "2026-01-05 10:21:02", "2026-01-05 10:23:01", "2026-01-06 10:20:01"]
    length = len(times)
    return pd.DataFrame({
        "created_at": pd.to_datetime(times, format="mixed"),
        "price": prices if prices is not None else [100., 102., 101., 101., 105., 200.],
        "qty": quantities if quantities is not None else [2, 1, 3, 1, 2, 1],
        "jumbo": [0] * length, "security_key": ["00662577"] * length,
        "source_id_key": [str(index + 1) for index in range(length)],
    })


def test_independent_minute_mathematics_and_daily_resets():
    source = trades()
    before = source.copy(deep=True)
    result = calculate_minute_features(source)
    pd.testing.assert_frame_equal(source, before)
    assert result.index.tolist() == list(pd.to_datetime(["2026-01-05 10:20", "2026-01-05 10:21", "2026-01-05 10:23", "2026-01-06 10:20"]))
    assert result["qty_sum"].tolist() == [3, 4, 2, 1]
    assert result["value_sum"].tolist() == [302, 404, 210, 200]
    assert result["deals_count"].tolist() == [2, 2, 1, 1]
    assert result["price_1m"].tolist() == [102, 101, 105, 200]
    assert result["count_U"].tolist() == [1, 0, 1, 0]
    assert result["count_D"].tolist() == [0, 1, 0, 0]
    assert result["diff"].tolist() == [1, -1, 1, 0]
    np.testing.assert_allclose(result["pct_change"], [.02, .01, .05, 0])
    np.testing.assert_allclose(result["vwap_1m"], [302/3, 101, 105, 200])
    np.testing.assert_allclose(result["price_diff_1m"], [np.nan, -1, 4, np.nan], equal_nan=True)
    np.testing.assert_allclose(result["vwap_slope_1m"], [np.nan, 1/3, 4, np.nan], atol=1e-13, equal_nan=True)
    np.testing.assert_allclose(result["z_score"], [0, -1/np.sqrt(2), 1/np.sqrt(2), 0])
    assert result["vwap_rolling_1h"].isna().all()
    assert not {"Y", "stage", "dummy_A", "Stage_time_A"} & set(result)


@pytest.mark.parametrize("day,expected", [
    ("2025-12-21", True), ("2025-12-22", True), ("2025-12-23", True),
    ("2025-12-24", True), ("2025-12-25", True), ("2025-12-26", False),
    ("2025-12-27", False), ("2026-01-01", True), ("2026-01-02", True),
    ("2026-01-03", False), ("2026-01-04", False), ("2026-01-05", True),
    ("2026-01-06", True), ("2026-01-07", True), ("2026-01-08", True),
])
def test_session_weekdays_and_rule_change(day, expected):
    source = trades([f"{day} 10:20:00"], [100.], [1])
    assert bool(len(filter_trading_hours(source, MinuteSettings()))) is expected


@pytest.mark.parametrize("day,closing", [("2025-12-21", "17:00"), ("2026-01-01", "17:00"), ("2026-01-02", "13:30")])
def test_exact_session_boundaries(day, closing):
    times = pd.to_datetime([f"{day} 10:19:59.999", f"{day} 10:20:00", f"{day} {closing}:00", f"{day} {closing}:00.001"], format="mixed")
    source = trades(times.tolist(), [100.] * 4, [1] * 4)
    assert filter_trading_hours(source, MinuteSettings())["source_id_key"].tolist() == ["2", "3"]


def test_observed_bar_rolling_window_with_gaps_and_day_reset():
    times = list(pd.date_range("2026-01-05 10:20", periods=61, freq="2min")) + [pd.Timestamp("2026-01-06 10:20")]
    result = calculate_minute_features(trades(times, list(range(100, 162)), [1] * 62))
    assert result["vwap_rolling_1h"].iloc[:59].isna().all()
    assert result["vwap_rolling_1h"].iloc[59] == 129.5
    assert result["vwap_rolling_1h"].iloc[60] == 130.5
    assert pd.isna(result["vwap_rolling_1h"].iloc[61])


def test_zero_quantity_affects_open_and_direction_before_bar_removal():
    source = trades(["2026-01-05 10:20:01", "2026-01-05 10:21:01"], [100., 110.], [0, 2])
    result = calculate_minute_features(source)
    assert len(result) == 1
    assert result.iloc[0]["count_U"] == 1
    assert result.iloc[0]["pct_change"] == pytest.approx(.1)
    assert result.iloc[0]["z_score"] == 0
    assert pd.isna(result.iloc[0]["price_diff_1m"])


def test_jumbo_removed_before_price_directions():
    source = trades(["2026-01-05 10:20:01", "2026-01-05 10:20:02", "2026-01-05 10:20:03"], [100., 200., 101.], [1, 50, 1])
    source.loc[1, "jumbo"] = 1
    result = calculate_minute_features(source)
    assert result.iloc[0]["value_sum"] == 201
    assert result.iloc[0]["count_U"] == 1
    assert result.iloc[0]["count_D"] == 0
    assert result.attrs["minute_features"]["jumbo_excluded_rows"] == 1


@pytest.mark.parametrize("prices", [[100.], [100., 100., 100.], [100., 101., 102.]])
def test_undefined_or_zero_sample_std_produces_zero_zscore(prices):
    result = calculate_minute_features(trades(list(pd.date_range("2026-01-05 10:20", periods=len(prices), freq="min")), prices, [1] * len(prices)))
    assert result["z_score"].eq(0).all()


def test_zero_open_price_preserves_legacy_infinity():
    result = calculate_minute_features(trades(["2026-01-05 10:20:01", "2026-01-05 10:21:01"], [0., 1.], [1, 1]))
    assert pd.isna(result["pct_change"].iloc[0])
    assert np.isposinf(result["pct_change"].iloc[1])


@pytest.mark.parametrize("defect", ["empty", "missing", "time", "timezone", "order", "nan", "inf", "negative", "fractional_qty", "security", "duplicate", "missing_id", "all_jumbo", "all_zero", "no_session"])
def test_invalid_or_unusable_input_fails_explicitly(defect):
    source = trades()
    if defect == "empty":
        source = source.iloc[:0]
    elif defect == "missing":
        source = source.drop(columns="price")
    elif defect == "time":
        source.loc[0, "created_at"] = pd.NaT
    elif defect == "timezone":
        source["created_at"] = source["created_at"].dt.tz_localize("UTC")
    elif defect == "order":
        source = source.iloc[::-1]
    elif defect in ("nan", "inf", "negative"):
        source.loc[0, "price"] = {"nan": np.nan, "inf": np.inf, "negative": -1}[defect]
    elif defect == "fractional_qty":
        source["qty"] = source["qty"].astype(float) + .5
    elif defect == "security":
        source.loc[0, "security_key"] = "00000001"
    elif defect == "duplicate":
        source.loc[1, "source_id_key"] = source.loc[0, "source_id_key"]
    elif defect == "missing_id":
        source.loc[0, "source_id_key"] = None
    elif defect == "all_jumbo":
        source["jumbo"] = 1
    elif defect == "all_zero":
        source["qty"] = 0
    elif defect == "no_session":
        source["created_at"] = source["created_at"] + pd.Timedelta(hours=10)
    with pytest.raises(ValueError):
        calculate_minute_features(source)


@pytest.mark.parametrize("values", [{"rolling_vwap_rows": 0}, {"rolling_vwap_min_periods": 61}, {"z_score_mode": "causal"}, {"before_weekdays": (7,)}, {"after_weekdays": (4,)}, {"before_start": "18:00"}, {"rule_change_date": "2026-01-01T01:00"}])
def test_invalid_settings(values):
    with pytest.raises(ValueError):
        replace(MinuteSettings(), **values)


@pytest.mark.regression
@pytest.mark.parametrize("ties", [False, True])
def test_isolated_legacy_functions_match_exactly(ties):
    times = list(pd.date_range("2025-12-21 10:20", periods=160, freq="17s")) + list(pd.date_range("2026-01-02 10:20", periods=75, freq="19s"))
    if ties:
        times = sorted(times + [times[20]] * 8 + [times[100]] * 8)
    length = len(times)
    source = trades(times, [100. + ((i * 7) % 19) / 10 for i in range(length)], [(i * 3) % 13 for i in range(length)])
    source.loc[::29, "jumbo"] = 1
    actual = calculate_minute_features(source)[FEATURE_COLUMNS]
    reference = legacy_minute_features(source)
    pd.testing.assert_frame_equal(actual, reference, check_exact=True)


@pytest.mark.causal
def test_future_append_changes_historical_zscore_only_for_completed_untied_bars():
    source = trades()
    prefix = calculate_minute_features(source)
    future = trades(["2026-01-06 10:21:01"], [300.], [1])
    future["source_id_key"] = "100"
    appended = calculate_minute_features(pd.concat([source, future], ignore_index=True)).loc[prefix.index]
    pd.testing.assert_frame_equal(prefix.drop(columns="z_score"), appended.drop(columns="z_score"), check_exact=True)
    assert not prefix["z_score"].equals(appended["z_score"])


def test_debug_snapshots_and_stable_minute_comparison_keys():
    snapshots = {}
    result = calculate_minute_features(trades(), debug_sink=lambda name, frame: snapshots.update({name: frame}))
    assert set(snapshots) == {"eligible_deals", "minute_aggregates", "minute_features"}
    left = comparison_keys(result.reset_index(), "00662577")
    report, mismatches = compare_frames(left.iloc[::-1], left, FEATURE_COLUMNS, input_rows=6, scope="fixture", run_id="test", equal_nan=True)
    assert mismatches.empty
    assert report["status"].eq("PASS").all()
    report, mismatches = compare_frames(left.iloc[1:], left, FEATURE_COLUMNS, input_rows=6, scope="fixture", run_id="test", equal_nan=True)
    assert "missing_actual_row" in mismatches["reason"].tolist()
    assert report.iloc[-1]["status"] == "FAIL"
    left["security_key"] = "00000001"
    with pytest.raises(ValueError, match="security"):
        comparison_keys(left, "00662577")




@pytest.mark.parametrize("actual,reference", [("0.0009765625", "0.000976563"), ("5024.8865463456", "5024.886546"), ("-29.30884488574929", "-29.30884489"), ("-2.3401885300700087e-05", "-2.34E-05")])
def test_observed_precision_diagnosis_is_separate_from_acceptance(actual, reference):
    from decimal import Decimal
    from tests.reference_tools.explain_minute_precision import displayed_value
    assert Decimal(actual) != Decimal(reference)
    assert displayed_value(actual, reference) == Decimal(reference)


@pytest.mark.causal
def test_partial_bar_is_not_final_before_its_close():
    source = trades(["2026-01-05 10:20:01", "2026-01-05 10:20:45"], [100., 110.], [1, 2])
    early = calculate_minute_features(source.iloc[:1])
    complete = calculate_minute_features(source)
    assert early.index.equals(complete.index)
    assert early.iloc[0]["price_1m"] == 100
    assert complete.iloc[0]["price_1m"] == 110
    assert complete.iloc[0]["qty_sum"] == 3


def test_validator_exports_strict_reports_and_rejects_stale_math(tmp_path, monkeypatch):
    from dataclasses import asdict
    import tests.reference_tools.validate_minute_features as validator
    source = tmp_path / "raw.csv"
    source.write_text("fixture")
    reference = calculate_minute_features(trades())[FEATURE_COLUMNS]
    result = reference.copy()
    result.insert(0, "security_key", "00662577")
    output = tmp_path / "minutes.csv"
    result.to_csv(output)
    saved = tmp_path / "reference.csv"
    reference.rename_axis("time").to_csv(saved, date_format="%d/%m/%Y %H:%M")
    manifest = {
        "run_id": "fixture", "security": "00662577", "input_rows": 6,
        "input_path": str(source), "output_path": str(output), "reference_path": str(saved),
        "requested_start": None, "requested_end": None,
        "output_min_timestamp": str(reference.index.min()), "output_max_timestamp": str(reference.index.max()),
        "settings": asdict(MinuteSettings()), "input_source_bytes": source.stat().st_size,
        "input_source_mtime_ns": source.stat().st_mtime_ns,
        "math_sha256": hashlib.sha256((ROOT / "production/minute_features.py").read_bytes()).hexdigest(),
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(validator, "legacy_minute_features", lambda *args, **kwargs: reference)
    report_dir = tmp_path / "reports"
    summary = validator.validate(path, report_dir)
    assert all(value["status"] == "PASS" for value in summary["comparison"].values())
    assert pd.read_csv(report_dir / "saved_reference_mismatches.csv").empty
    report = pd.read_csv(report_dir / "saved_reference_validation.csv")
    assert report["coverage_status"].eq("FULL_SUPPLIED_DEALS").all()
    assert summary["output_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        validator.validate(path, report_dir)
    manifest["math_sha256"] = "changed"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="mathematics changed"):
        validator.validate(path, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()

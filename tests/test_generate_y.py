"""Offline-label mathematical goldens, frozen regression, and timing boundaries."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from production.generate_y import LABEL_COLUMNS, add_marker_counts, assign_daily_labels, fill_window_gaps, generate_offline_y, label_one_day, marker_points
from production.trend_windows import LabelSettings, adjust_windows_to_extreme, search_trend_windows, select_best_windows
from tests.reference_tools.validate_generate_y import legacy_namespace
from production.label_tail import extend_extreme_labels


def minute_day(prices=None, *, date="2026-01-05", frequency="min"):
    prices = list(prices) if prices is not None else list(range(100, 141))
    length = len(prices)
    index = pd.date_range(f"{date} 10:20", periods=length, freq=frequency, name="created_at")
    return pd.DataFrame({"security_key": "00662577", "vwap_1m": np.asarray(prices, dtype=float), "price_1m": np.asarray(prices, dtype=float), "qty_sum": np.arange(length) + 1, "value_sum": np.asarray(prices) * (np.arange(length) + 1), "deals_count": np.arange(length) % 5 + 1, "pct_change": 0., "count_U": np.arange(length), "count_D": np.arange(length)[::-1], "diff": np.arange(length) * 2 - length, "vwap_slope_1m": np.concatenate(([np.nan], np.diff(prices))), "z_score": np.zeros(length)}, index=index)


def window(start=0, end=30, trend="increasing", **values):
    base = pd.Timestamp("2026-01-05 10:20")
    return {"window_start": base + pd.Timedelta(minutes=start), "window_end": base + pd.Timedelta(minutes=end), "trend": trend, **values}


def test_monotonic_kendall_exact_probability_and_independent_labels():
    day = minute_day()
    original = day.copy(deep=True)
    candidates = search_trend_windows(day, LabelSettings())
    best = select_best_windows(candidates)
    assert len(best) == 1
    assert best.iloc[0]["window_size"] == 41
    assert best.iloc[0]["tau"] == 1
    assert best.iloc[0]["p_value"] == pytest.approx(2 / float(__import__('math').factorial(41)))
    labeled, windows, summary = generate_offline_y(day)
    assert labeled["Y"].tolist() == [2.] * 15 + [1.] * 15 + [0.] * 11
    assert labeled["f1_flag"].eq(0).all()
    assert summary.iloc[0]["status"] == "ok"
    assert windows.iloc[0]["adjustment_applied"]
    pd.testing.assert_frame_equal(day, original)


def test_decreasing_labels_and_constant_no_trend():
    falling, _, _ = generate_offline_y(minute_day(range(141, 100, -1)))
    assert falling["Y"].tolist() == [-2.] * 15 + [-1.] * 15 + [0.] * 11
    flat, windows, summary = generate_offline_y(minute_day([100.] * 41))
    assert flat["Y"].eq(0).all()
    assert windows.iloc[0]["trend"] == "no significant trend"
    assert summary.iloc[0]["status"] == "no_significant_trend_sections"


def test_zero_open_and_direction_mismatch_are_rejected():
    settings = LabelSettings(min_periods=25, max_periods=25)
    assert search_trend_windows(minute_day([100. + i for i in range(24)] + [90.]), settings).empty
    assert search_trend_windows(minute_day([0.] + list(range(1, 25))), settings).empty


def test_tied_price_kendall_statistic_uses_tau_b():
    settings = LabelSettings(min_periods=3, max_periods=3, alpha=1, min_abs_tau=0, min_abs_change_pct=0)
    candidate = search_trend_windows(minute_day([100., 100., 101.]), settings).iloc[0]
    assert candidate["tau"] == pytest.approx(2 / np.sqrt(6))
    assert candidate["p_value"] == pytest.approx(.22067136191984693)


def test_inclusive_nonoverlap_and_ranking_precedence():
    candidates = pd.DataFrame([window(0, 30, p_value=.01, tau=.6, window_size=31), window(30, 60, p_value=.001, tau=.5, window_size=31), window(61, 90, p_value=.001, tau=.7, window_size=30)])
    selected = select_best_windows(candidates)
    assert selected["window_start"].tolist() == [pd.Timestamp("2026-01-05 11:21"), pd.Timestamp("2026-01-05 10:50")]
    assert len(selected) == 2


def test_extreme_first_tie_and_original_statistics_are_preserved():
    day = minute_day([100, 101, 105, 105, 104, 103])
    best = pd.DataFrame([window(0, 5, window_size=6, n_points=6, end_idx=5, end_vwap=103, change=3, change_pct=3, tau=.7, p_value=.01, deals_count=20, total_qty=30)])
    adjusted = adjust_windows_to_extreme(best, day, min_points=3)
    row = adjusted.iloc[0]
    assert row["window_end"] == day.index[2]
    assert row["window_size"] == 3
    assert row["original_window_end"] == day.index[5]
    assert row["tau"] == .7 and row["p_value"] == .01
    assert row["end_vwap"] == 105
    assert row["deals_count"] == day["deals_count"].iloc[:3].sum()
    retained = adjust_windows_to_extreme(best, day, min_points=4).iloc[0]
    assert retained["window_end"] == day.index[5]
    assert not retained["adjustment_applied"]
    assert retained["adjustment_reason"] == "adjusted_window_too_short_keep_original_3_points"


def test_gap_rows_copy_diagnostics_and_retain_elapsed_minute_boundaries():
    day = minute_day(range(100, 181))
    best = pd.DataFrame([window(10, 30, tau=.8), window(50, 60, trend="decreasing", tau=-.9)])
    filled = fill_window_gaps(best, day)
    assert filled["trend"].tolist() == ["no significant trend", "increasing", "no significant trend", "decreasing", "no significant trend"]
    assert filled.iloc[2]["window_start"] == day.index[31]
    assert filled.iloc[2]["window_end"] == day.index[49]
    assert filled.iloc[2]["tau"] == .8


def test_label_overlap_write_order_and_final_eleven_inclusive_minutes():
    day = minute_day(range(100, 181))
    windows = pd.DataFrame([window(0, 30), window(40, 80, trend="decreasing")])
    actual = assign_daily_labels(day, windows)
    expected = legacy_namespace()["create_y_for_day"](day, windows)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True, check_freq=False)
    assert actual.loc[day.index[30], "Y"] == -2
    assert actual.loc[day.index[10], "Y"] == 1
    assert actual["Y"].iloc[-11:].eq(0).all()


def test_daily_markers_use_strict_quantity_threshold():
    day = minute_day()
    day["qty_sum"] = 10
    day["z_score"] = 2
    first, second = marker_points(day)
    assert first.empty and second.empty
    day.loc[day.index[-1], "qty_sum"] = 11
    first, second = marker_points(day)
    assert first.index.tolist() == [day.index[-1]]
    windows = add_marker_counts(pd.DataFrame([window(0, 40)]), first, second)
    assert windows.iloc[0]["f1_count"] == 1
    assert windows.iloc[0]["f_total"] == 1


def test_short_day_preserves_missing_marker_and_date_metadata():
    day = minute_day(range(100, 110))
    labeled, windows, summaries = generate_offline_y(day)
    assert labeled["Y"].eq(0).all()
    assert labeled[["target_date", "f1_flag", "f2_flag"]].isna().all().all()
    assert windows.empty
    assert summaries.iloc[0]["status"] == "not_enough_rows_Y_set_to_0"


@pytest.mark.regression
@pytest.mark.parametrize("kind", ["up", "down", "ties", "mixed", "gaps", "flat"])
def test_every_intermediate_matches_frozen_scalar_functions(kind):
    rng = np.random.default_rng(72)
    prices = np.arange(45, dtype=float) + 100
    if kind == "down": prices = prices[::-1]
    elif kind == "ties": prices = np.floor(prices / 3)
    elif kind == "mixed": prices = 100 + np.cumsum(rng.choice([-3, -1, 1, 4], 45))
    elif kind == "flat": prices[:] = 100
    day = minute_day(prices, frequency="3min" if kind == "gaps" else "min")
    settings = LabelSettings(max_periods=40)
    namespace = legacy_namespace(settings)
    old_input = day.reset_index().rename(columns={"vwap_1m": "vwap"})
    old_candidates = namespace["mann_kendall_search_windows"](old_input, max_periods=40)
    new_candidates = search_trend_windows(day, settings)
    pd.testing.assert_frame_equal(new_candidates, old_candidates, check_exact=True)
    new_labeled, new_windows, new_summary = label_one_day(day, settings)
    old_labeled, old_windows, old_summary = namespace["process_one_day"](day, day.index[0])
    old_labeled["Y"] = extend_extreme_labels(old_labeled["Y"])
    pd.testing.assert_frame_equal(new_labeled, old_labeled, check_exact=True, check_freq=False)
    pd.testing.assert_frame_equal(new_windows, old_windows, check_exact=True)
    assert {key: new_summary[key] for key in old_summary} == old_summary


@pytest.mark.causal
def test_future_append_relabels_previous_final_tail_and_days_remain_separate():
    prefix, _, _ = generate_offline_y(minute_day(range(100, 141)))
    full, _, _ = generate_offline_y(minute_day(range(100, 151)))
    assert prefix["Y"].iloc[-11:].eq(0).all()
    assert full.loc[prefix.index, "Y"].iloc[-10:-1].eq(1).all()
    assert full.loc[prefix.index, "Y"].iloc[-1] == 0
    second = minute_day(range(200, 241), date="2026-01-06")
    together, _, _ = generate_offline_y(pd.concat([minute_day(), second]))
    pd.testing.assert_series_equal(together.loc[prefix.index, "Y"], prefix["Y"], check_exact=True, check_freq=False)


def test_stage_and_marker_changes_do_not_change_y_and_debug_is_opt_in():
    day = minute_day()
    baseline, _, _ = generate_offline_y(day)
    day["stage"] = "W"
    day["dummy_W"] = 1
    day["z_score"] = 2
    exported = {}
    changed, _, _ = generate_offline_y(day, debug_sink=lambda name, frame: exported.update({name: frame}))
    pd.testing.assert_series_equal(changed["Y"], baseline["Y"], check_exact=True)
    assert set(exported) == {"trend_candidates", "selected_windows", "adjusted_windows", "filled_windows"}


@pytest.mark.parametrize("defect", ["empty", "missing", "duplicate", "unsorted", "timezone", "seconds", "security", "nan_vwap", "inf", "negative_qty", "labels_present"])
def test_invalid_inputs_fail_explicitly(defect):
    day = minute_day()
    if defect == "empty": day = day.iloc[:0]
    elif defect == "missing": day = day.drop(columns="vwap_1m")
    elif defect == "duplicate": day = pd.concat([day, day.iloc[:1]]).sort_index()
    elif defect == "unsorted": day = day.iloc[::-1]
    elif defect == "timezone": day.index = day.index.tz_localize("UTC")
    elif defect == "seconds": day.index += pd.Timedelta(seconds=1)
    elif defect == "security": day.loc[day.index[0], "security_key"] = "00000001"
    elif defect == "nan_vwap": day.loc[day.index[0], "vwap_1m"] = np.nan
    elif defect == "inf": day.loc[day.index[0], "z_score"] = np.inf
    elif defect == "negative_qty": day.loc[day.index[0], "qty_sum"] = -1
    elif defect == "labels_present": day["Y"] = 0
    with pytest.raises(ValueError): generate_offline_y(day)


@pytest.mark.parametrize("values", [{"min_periods": 1}, {"max_periods": 5}, {"top_n_windows": 0}, {"alpha": 0}, {"min_abs_tau": 2}, {"min_abs_change_pct": -1}, {"adjust_end_to_extreme": "True"}])
def test_invalid_label_settings(values):
    with pytest.raises(ValueError): replace(LabelSettings(), **values)


def test_offline_adapter_manifest_bounds_debug_limit_and_no_overwrite(tmp_path):
    from tests.reference_tools.run_generate_y import ROOT, run_generate_y
    from tests.reference_tools.run_stage_matcher import file_sha256
    day = minute_day()
    path = tmp_path / "minutes.csv"
    day.to_csv(path)
    source = {"security": "00662577", "output_rows": len(day), "output_path": str(path), "math_sha256": file_sha256(ROOT / "production/minute_features.py")}
    manifest = tmp_path / "input.json"
    manifest.write_text(json.dumps(source))
    config = yaml.safe_load((ROOT / "tests/fixtures/config/settings.yaml").read_text())
    config["paths"].update({"logs": str(tmp_path / "logs"), "output": str(tmp_path / "outputs"), "debug": str(tmp_path / "debug")})
    config["debug"]["max_rows_per_export"] = 2
    settings = tmp_path / "settings.yaml"
    settings.write_text(yaml.safe_dump(config))
    output = tmp_path / "labels.csv"
    result = run_generate_y(settings, input_manifest=manifest, start="2026-01-05", end="2026-01-05", output=output, debug=True)
    assert result["offline_only"] is True and result["live_ready"] is False
    assert result["validation_status"] == "NOT_RUN"
    assert result["output_rows"] == 41
    assert all(len(pd.read_csv(path)) <= 2 for path in result["debug_paths"])
    with pytest.raises(FileExistsError): run_generate_y(settings, input_manifest=manifest, output=output)


@pytest.mark.regression
@pytest.mark.parametrize("date", ["2025-03-26", "2025-04-02"])
def test_supplied_real_minute_features_match_frozen_daily_pipeline(date):
    from tests.reference_tools.run_generate_y import ROOT
    data = pd.read_csv(ROOT / "data/reference/historical/minute_full_with_y_adjusted_with_stage_time00662577.csv", float_precision="round_trip")
    data["created_at"] = pd.to_datetime(data.pop("time"), format="%d/%m/%Y %H:%M")
    data = data.loc[data["created_at"].dt.normalize().eq(pd.Timestamp(date))].drop(columns=LABEL_COLUMNS)
    data["security_key"] = "00662577"
    day = data.set_index("created_at")
    settings = LabelSettings()
    actual, windows, summary = label_one_day(day, settings)
    expected, old_windows, old_summary = legacy_namespace(settings)["process_one_day"](day, date)
    expected["Y"] = extend_extreme_labels(expected["Y"])
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    pd.testing.assert_frame_equal(windows, old_windows, check_exact=True)
    assert {key: summary[key] for key in old_summary} == old_summary


def test_existing_adjustment_switch_preserves_unadjusted_frozen_behavior():
    day = minute_day(list(range(100, 135)) + list(range(135, 125, -1)))
    settings = LabelSettings(adjust_end_to_extreme=False)
    actual, windows, summary = label_one_day(day, settings)
    expected, old_windows, old_summary = legacy_namespace(settings)["process_one_day"](day, day.index[0])
    expected["Y"] = extend_extreme_labels(expected["Y"])
    pd.testing.assert_frame_equal(actual, expected, check_exact=True, check_freq=False)
    pd.testing.assert_frame_equal(windows, old_windows, check_exact=True)
    assert {key: summary[key] for key in old_summary} == old_summary


def test_significance_is_strict_and_strength_change_limits_are_inclusive():
    day = minute_day([100., 150., 200.])
    settings = LabelSettings(min_periods=3, max_periods=3, alpha=1/3, min_abs_tau=1, min_abs_change_pct=100)
    assert search_trend_windows(day, settings).empty
    accepted = search_trend_windows(day, replace(settings, alpha=.34))
    assert len(accepted) == 1
    assert accepted.iloc[0]["change_pct"] == 100


def test_label_validator_handles_short_metadata_and_exports_unequal_labels(tmp_path):
    from tests.reference_tools.run_generate_y import label_math_hashes
    from tests.reference_tools.run_stage_matcher import file_sha256
    from tests.reference_tools.validate_generate_y import validate
    data = pd.concat([minute_day(), minute_day(range(100, 110), date="2026-01-06")])
    result, _, _ = generate_offline_y(data)
    actual = tmp_path / "labels.csv"
    result.to_csv(actual)
    reference = result[LABEL_COLUMNS].copy()
    reference["target_date"] = pd.to_datetime(reference["target_date"]).dt.strftime("%d/%m/%Y")
    reference.index.name = "time"
    saved = tmp_path / "reference.csv"
    reference.to_csv(saved, date_format="%d/%m/%Y %H:%M")
    upstream = tmp_path / "upstream.json"
    upstream.write_text(json.dumps({"requested_start": None, "requested_end": None}))
    manifest = {"run_id": "fixture", "security": "00662577", "offline_only": True, "math_hashes": label_math_hashes(), "output_path": str(actual), "output_sha256": file_sha256(actual), "reference_path": str(saved), "input_manifest": str(upstream), "input_rows": len(data), "stage_source": "NO_STAGE_INPUT", "requested_start": None, "requested_end": None, "label_counts": {}}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    summary = validate(path, tmp_path / "pass")
    assert summary["status"] == "PASS"
    assert pd.read_csv(tmp_path / "pass/generate_y_mismatches.csv").empty
    with pytest.raises(FileExistsError): validate(path, tmp_path / "pass")
    reference.iloc[0, reference.columns.get_loc("Y")] = -2
    reference.to_csv(saved, date_format="%d/%m/%Y %H:%M")
    summary = validate(path, tmp_path / "fail")
    assert summary["status"] == "FAIL"
    assert summary["mismatches"] == 1

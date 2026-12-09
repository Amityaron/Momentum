"""Historical event mathematics, overlap behavior, frozen regression, and timing."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from production.outliers import EVENT_COLUMNS, SIGNAL_COLUMNS, THRESHOLDS, OutlierSettings, add_rolling_thresholds, confirm_one_day, detect_outliers, prepare_event_minutes
from production.event_features import aggregate_event_areas, aggregate_y, enrich_event_prices, event_availability_audit
from tests.reference_tools.validate_outliers import legacy_events


def minutes(length=10, *, date="2026-01-05"):
    index = pd.date_range(f"{date} 10:00", periods=length, freq="min", name="created_at")
    return pd.DataFrame({"security_key": "00662577", "target_date": index.normalize(), "qty_sum": np.arange(length) + 1, "price_1m": np.arange(length) + 100., "diff": np.zeros(length), "z_score": np.zeros(length), "vwap_slope_1m": np.zeros(length), "deals_count": np.arange(length) + 1, "Y": np.zeros(length), "Stage_time_A": np.ones(length), "Stage_time_B": 0., "Stage_time_W": 0., "dummy_A": 1, "dummy_B": 0, "dummy_W": 0}, index=index)


def controlled(volume_positions=(), move_positions=(), length=8):
    frame = minutes(length).reset_index().rename(columns={"created_at": "time"})
    for column, value in zip(THRESHOLDS, [1e6, -10., 10., -5., 5.]):
        frame[column] = value
    frame.loc[list(volume_positions), "qty_sum_q95_2h"] = 0
    frame.loc[list(move_positions), "diff"] = 20
    return frame


def test_day_filter_counts_before_removing_first_missing_slope():
    long, short = minutes(100), minutes(99, date="2026-01-06")
    long.loc[long.index[0], "vwap_slope_1m"] = np.nan
    short.loc[short.index[0], "vwap_slope_1m"] = np.nan
    frame = pd.concat([long, short])
    prepared, coverage = prepare_event_minutes(frame, OutlierSettings())
    assert len(prepared) == 99
    assert coverage["date_retained"].tolist() == [True, False]
    assert coverage["retained_rows"].tolist() == [99, 0]


def test_elapsed_rolling_left_boundary_current_exclusion_and_day_reset():
    frame = minutes(4).reset_index().rename(columns={"created_at": "time"})
    frame["time"] = pd.to_datetime(["2026-01-05 10:00", "2026-01-05 11:00", "2026-01-05 12:00", "2026-01-05 12:01"])
    frame["qty_sum"] = [10, 20, 30, 40]
    result = add_rolling_thresholds(frame, OutlierSettings())
    assert pd.isna(result.iloc[0]["qty_sum_q95_2h"])
    assert result.iloc[1]["qty_sum_q95_2h"] == 10
    assert result.iloc[2]["qty_sum_q95_2h"] == 19.5
    assert result.iloc[3]["qty_sum_q95_2h"] == 29.5
    tomorrow = frame.copy()
    tomorrow["time"] += pd.Timedelta(days=1)
    tomorrow["target_date"] += pd.Timedelta(days=1)
    combined = add_rolling_thresholds(pd.concat([frame, tomorrow]), OutlierSettings())
    assert pd.isna(combined.iloc[4]["qty_sum_q95_2h"])


def test_current_volume_movement_and_stage_dummies_cannot_confirm_themselves():
    frame = controlled((3,), (3,))
    frame["dummy_A"] = 1
    frame["stage_dummy_outlier"] = True
    result, ledger = confirm_one_day(frame, OutlierSettings())
    assert result.loc[3, "vol_outlier"] and result.loc[3, "move_outlier"]
    assert not result["event_area"].any()
    assert not ledger.iloc[0]["confirmed"]


def test_nearest_confirmation_tie_prefers_backward_and_reasons_are_ordered():
    frame = controlled((3,), (2, 4))
    frame.loc[2, "z_score"] = -2
    frame.loc[2, "vwap_slope_1m"] = -5
    result, ledger = confirm_one_day(frame, OutlierSettings())
    row = result.loc[result["event_area"]].iloc[0]
    assert row["event_relation"] == "move_before_volume"
    assert row["event_confirm_time"] == frame.loc[2, "time"]
    assert row["event_distance_minutes"] == 1
    assert result.loc[2, "move_outlier_reason"] == "diff|z|vwap_slope"
    assert ledger.iloc[0]["surviving_area_rows"] == 2


@pytest.mark.parametrize("distance,confirmed", [(1, True), (3, True), (4, False)])
def test_confirmation_uses_elapsed_minutes_and_inclusive_three_minute_limit(distance, confirmed):
    frame = controlled((0,), (1,), length=2)
    frame.loc[1, "time"] = frame.loc[0, "time"] + pd.Timedelta(minutes=distance)
    _, ledger = confirm_one_day(frame, OutlierSettings())
    assert bool(ledger.iloc[0]["confirmed"]) is confirmed


def test_overlaps_overwrite_ids_and_keep_old_point_flags():
    frame = controlled((2, 3, 4), (2, 4))
    result, ledger = confirm_one_day(frame, OutlierSettings())
    area = result.loc[result["event_area"]]
    assert area["event_id"].tolist() == [3., 3., 3.]
    assert area["event_volume_point"].sum() == 3
    assert area["event_confirm_point"].sum() == 2
    assert ledger["fully_overwritten"].tolist() == [True, True, False]
    assert ledger["overwritten_existing_rows"].tolist() == [0, 2, 3]
    events = enrich_event_prices(aggregate_event_areas(result), result, OutlierSettings())
    assert events["event_id"].tolist() == [3.]
    assert events.iloc[0]["rows_in_event_area"] == 3
    assert events.iloc[0]["Stage_time_A"] == 3
    assert events.iloc[0]["event_area_max_seconds"] == 180
    assert events.iloc[0]["Stage_time_A_share_of_event"] == 3/180


@pytest.mark.parametrize("values,expected", [([-2, 2, 0], 99), ([-2, 1, 1], -2), ([2, -1, -1], 2), ([-1, 1], -1), ([0, 0, 1], 0)])
def test_offline_y_conflict_precedence_and_smallest_mode_tie(values, expected):
    assert aggregate_y(pd.Series(values)) == expected


def test_price_enrichment_nearest_tie_tolerance_and_percentage_units():
    date = pd.Timestamp("2026-01-05")
    events = pd.DataFrame({"security_key": ["00662577"], "target_date": [date], "event_id": [1.], "event_confirm_time": [date + pd.Timedelta(hours=10, minutes=5)]})
    rows = pd.DataFrame({"target_date": [date] * 5, "time": pd.to_datetime(["2026-01-05 10:02", "2026-01-05 10:04", "2026-01-05 10:05", "2026-01-05 10:06", "2026-01-05 10:08"]), "price_1m": [100., 110., 125., 130., 140.]})
    result = enrich_event_prices(events, rows, OutlierSettings())
    assert result.iloc[0]["p_t_plus_2_actual_time"] == rows.iloc[3]["time"]
    assert result.iloc[0]["p_t_minus_2_actual_time"] == rows.iloc[0]["time"]
    assert result.iloc[0]["pct_change_p_t_plus_2_vs_p_t"] == pytest.approx(4)
    assert result.iloc[0]["pct_change_p_t_vs_p_t_minus_2"] == pytest.approx(25)
    missing = enrich_event_prices(events, rows.iloc[2:3], OutlierSettings())
    assert pd.isna(missing.iloc[0]["p_t_plus_2_price_1m"])


@pytest.mark.regression
@pytest.mark.parametrize("seed", range(4))
def test_all_frozen_threshold_flags_overlaps_and_event_aggregates_match(seed):
    rng = np.random.default_rng(seed)
    frame = minutes(130)
    frame["qty_sum"] = rng.integers(1, 300, len(frame))
    frame["diff"] = rng.integers(-30, 30, len(frame))
    frame["vwap_slope_1m"] = rng.normal(size=len(frame))
    frame["z_score"] = rng.normal(size=len(frame)) * 2
    frame["Y"] = rng.choice([-2, -1, 0, 1, 2], len(frame))
    frame.loc[frame.index[0], "vwap_slope_1m"] = np.nan
    original = frame.copy(deep=True)
    rows, _, _ = detect_outliers(frame)
    events = enrich_event_prices(aggregate_event_areas(rows), rows, OutlierSettings())
    frozen_rows, frozen_events = legacy_events(frame)
    pd.testing.assert_frame_equal(rows[frozen_rows.columns], frozen_rows, check_exact=True)
    pd.testing.assert_frame_equal(events[frozen_events.columns], frozen_events, check_exact=True)
    pd.testing.assert_frame_equal(frame, original)


def test_no_event_output_and_optional_y_stage_defaults_are_explicit():
    frame = minutes(110)
    frame["qty_sum"] = np.arange(110, 0, -1)
    frame = frame.drop(columns=["Y", "Stage_time_A", "Stage_time_B", "Stage_time_W", "dummy_A", "dummy_B", "dummy_W"])
    rows, ledger, _ = detect_outliers(frame)
    assert ledger.empty
    aggregate = aggregate_event_areas(rows)
    assert "Y_agg" not in aggregate and "Y_hat" not in aggregate
    assert len(aggregate.attrs["defaulted_stage_columns"]) == 6
    events = enrich_event_prices(aggregate, rows, OutlierSettings())
    assert events.empty
    audit = event_availability_audit(events, OutlierSettings())
    assert audit.empty


@pytest.mark.causal
def test_threshold_prefix_is_stable_but_future_movement_confirms_an_earlier_volume():
    frame = minutes(110)
    short, _ = prepare_event_minutes(frame.iloc[:105], OutlierSettings())
    full, _ = prepare_event_minutes(frame, OutlierSettings())
    a = add_rolling_thresholds(short, OutlierSettings())
    b = add_rolling_thresholds(full, OutlierSettings())
    pd.testing.assert_frame_equal(a[THRESHOLDS], b.iloc[:105][THRESHOLDS], check_exact=True)
    controlled_frame = controlled((3,), (5,))
    prefix, _ = confirm_one_day(controlled_frame.iloc[:4], OutlierSettings())
    complete, _ = confirm_one_day(controlled_frame, OutlierSettings())
    assert not prefix["event_area"].any()
    assert complete.loc[3, "event_area"]
    events = enrich_event_prices(aggregate_event_areas(complete), complete, OutlierSettings())
    audit = event_availability_audit(events, OutlierSettings())
    assert audit.iloc[0]["full_search_horizon_bar_close"] == controlled_frame.loc[3, "time"] + pd.Timedelta(minutes=4)
    assert not audit.iloc[0]["live_ready"]
    assert "UNVERIFIED" in audit.iloc[0]["known_at_status"]


def test_stage_and_y_do_not_affect_confirmation():
    frame = minutes(110)
    a, _, _ = detect_outliers(frame)
    frame["dummy_A"], frame["dummy_W"], frame["Y"] = 0, 1, -2
    frame["stage_dummy_outlier"] = True
    b, _, _ = detect_outliers(frame)
    pd.testing.assert_frame_equal(a[EVENT_COLUMNS + SIGNAL_COLUMNS], b[EVENT_COLUMNS + SIGNAL_COLUMNS], check_exact=True)
    c, _, _ = detect_outliers(frame.drop(columns="Y"))
    pd.testing.assert_frame_equal(b[EVENT_COLUMNS + SIGNAL_COLUMNS], c[EVENT_COLUMNS + SIGNAL_COLUMNS], check_exact=True)


@pytest.mark.parametrize("defect", ["empty", "missing", "duplicate", "order", "timezone", "security", "nan_qty", "infinite", "negative_qty", "bad_y", "bad_date", "already_detected"])
def test_invalid_event_inputs_fail_explicitly(defect):
    frame = minutes(110)
    if defect == "empty": frame = frame.iloc[:0]
    elif defect == "missing": frame = frame.drop(columns="qty_sum")
    elif defect == "duplicate": frame = pd.concat([frame, frame.iloc[:1]]).sort_index()
    elif defect == "order": frame = frame.iloc[::-1]
    elif defect == "timezone": frame.index = frame.index.tz_localize("UTC")
    elif defect == "security": frame.loc[frame.index[0], "security_key"] = "00000001"
    elif defect == "nan_qty": frame["qty_sum"] = np.nan
    elif defect == "infinite": frame["z_score"] = np.inf
    elif defect == "negative_qty": frame["qty_sum"] = -1
    elif defect == "bad_y": frame["Y"] = 99
    elif defect == "bad_date": frame["target_date"] += pd.Timedelta(days=1)
    elif defect == "already_detected": frame["vol_outlier"] = False
    with pytest.raises(ValueError): detect_outliers(frame)


@pytest.mark.parametrize("values", [{"closed": "both"}, {"ignore_current_minute": False}, {"stage_dummy_confirmation": True}, {"volume_quantile": 2}, {"movement_quantiles": (.9, .1)}, {"lookforward_minutes": 0}, {"min_rows_per_date": 0}, {"z_low": 3}])
def test_invalid_or_unapproved_event_settings(values):
    with pytest.raises(ValueError): replace(OutlierSettings(), **values)


def test_all_dates_filtered_out_still_produce_defined_empty_event_schema():
    rows, ledger, coverage = detect_outliers(minutes(10))
    assert rows.empty and ledger.empty
    assert not coverage["date_retained"].any()
    events = enrich_event_prices(aggregate_event_areas(rows), rows, OutlierSettings())
    assert events.empty
    assert {"event_id", "event_start", "p_t_plus_2_actual_time", "Y_agg"} <= set(events)
    assert event_availability_audit(events, OutlierSettings()).empty


@pytest.mark.parametrize("labeled", [True, False])
def test_event_adapter_optional_y_debug_provenance_and_no_overwrite(tmp_path, labeled):
    from tests.reference_tools.run_outliers import ROOT, run_outliers
    from tests.reference_tools.run_stage_matcher import file_sha256
    frame = minutes(110)
    if not labeled:
        frame = frame.drop(columns="Y")
    path = tmp_path / "minutes.csv"
    frame.to_csv(path)
    upstream = {"security": "00662577", "stage_source": "computed", "output_path": str(path), "output_rows": len(frame), "math_sha256": file_sha256(ROOT / "production/stage_matcher.py"), "output_sha256": file_sha256(path)}
    if labeled:
        from tests.reference_tools.run_generate_y import label_math_hashes
        upstream["math_hashes"] = label_math_hashes()
    manifest = tmp_path / "input.json"
    manifest.write_text(json.dumps(upstream))
    config = yaml.safe_load((ROOT / "tests/fixtures/config/settings.yaml").read_text())
    config["paths"].update({"logs": str(tmp_path / "logs"), "debug": str(tmp_path / "debug")})
    config["debug"]["max_rows_per_export"] = 3
    settings = tmp_path / "settings.yaml"
    settings.write_text(yaml.safe_dump(config))
    output = tmp_path / "events.csv"
    result = run_outliers(settings, input_manifest=manifest, output=output, debug=True)
    assert result["has_offline_y"] is labeled
    assert result["output_rows"] > 0
    assert result["validation_status"] == "NOT_RUN" and not result["live_ready"]
    actual = pd.read_csv(output)
    assert ("Y_agg" in actual) is labeled
    assert ("Y_hat" in actual) is labeled
    assert all(len(pd.read_csv(path)) <= 3 for path in result["debug_paths"])
    with pytest.raises(FileExistsError): run_outliers(settings, input_manifest=manifest, output=output)
    if labeled:
        upstream["math_hashes"]["label_tail"] = "0" * 64
        manifest.write_text(json.dumps(upstream))
        with pytest.raises(ValueError, match="Upstream mathematics changed"):
            run_outliers(settings, input_manifest=manifest, output=tmp_path / "tampered.csv")
    with pytest.raises(ValueError, match="exactly one"):
        run_outliers(settings)

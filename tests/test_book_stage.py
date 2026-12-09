"""Independent mathematical examples and isolated legacy function regressions."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from production.book_stage import (
    BookStageSettings, DISTANCES, THRESHOLDS, calculate_book_features,
    calculate_book_stage, classify_block, classify_book_features,
    depth_weighted_price, safe_quantile,
)


def books(times=("2026-01-05 10:11:00",), quantity=10000):
    rows = []
    for number, timestamp in enumerate(times, 1):
        row = {"id": str(number), "source_id_key": str(number), "security_key": "00662577", "created_at": pd.Timestamp(timestamp), "trading_phase": "T", "security_status": "A"}
        for level in range(1, 6):
            row[f"bid_price_{level}"] = 110 - 10 * level
            row[f"ask_price_{level}"] = 100 + 10 * level
            row[f"bid_quantity_{level}"] = quantity
            row[f"ask_quantity_{level}"] = quantity
        rows.append(row)
    return pd.DataFrame(rows)


def historical_features():
    frame = calculate_book_features(books(("2026-01-02 10:11:00", "2026-01-02 12:11:00", "2026-01-05 10:11:00", "2026-01-06 10:11:00", "2026-01-07 10:11:00", "2026-01-07 12:09:00", "2026-01-07 12:10:00")))
    frame["distance_bid"] = [0, 10, 20, 30, -1, 1000, 100000]
    frame["distance_ask"] = [10, 20, 30, 40, -1, 1000, 100000]
    frame["distance_bid_hat"] = [100, 110, 120, 130, 1000, 1000, 100000]
    frame["distance_ask_hat"] = [200, 210, 220, 230, 1000, 1000, 100000]
    return frame


def test_independent_partial_budget_weighted_prices():
    frame = books(quantity=10)
    assert depth_weighted_price(frame, "bid", 12).iloc[0] == pytest.approx(1200 / (10 + 200 / 90))
    assert depth_weighted_price(frame, "ask", 12).iloc[0] == pytest.approx(1200 / (10 + 100 / 120))
    assert np.isnan(depth_weighted_price(frame, "bid", 100000).iloc[0])


def test_exact_budget_and_legacy_five_cent_tolerance():
    frame = books(quantity=0)
    frame.loc[0, "bid_quantity_1"] = 1
    assert depth_weighted_price(frame, "bid", 1).iloc[0] == 100
    assert depth_weighted_price(frame, "bid", 1.0004).iloc[0] == 100
    assert np.isnan(depth_weighted_price(frame, "bid", 1.0006).iloc[0])
    assert np.isnan(depth_weighted_price(frame, "bid", 0).iloc[0])


def test_independent_values_spreads_intervals_and_distances():
    result = calculate_book_features(books()).iloc[0]
    assert result["V_bid_1"] == 10000
    assert result["V_ask_5"] == 15000
    assert result["bid_agg"] == 40
    assert result["ask_agg"] == 65
    assert result["bid_weighted_price"] == 80
    assert result["ask_weighted_price"] == 130
    assert result["bid_spread"] == 25
    assert result["ask_spread"] == 18.18
    assert result["interval_10K"] == 10
    assert result["ask_interval_50K"] == 13.64
    assert np.isnan(result["bid_interval_50K"])
    assert result["distance_bid"] == .16
    assert result["distance_ask"] == pytest.approx(65 / 181.8)
    assert result["distance_bid_hat"] == 1.6
    assert result["distance_ask_hat"] == pytest.approx(65 / 18.18)


def test_cross_interval_keeps_legacy_nan_comparison_behavior():
    frame = books()
    for level in range(1, 6):
        frame[f"bid_quantity_{level}"] = 1000
    assert np.isnan(depth_weighted_price(frame, "bid", 10000).iloc[0])
    baseline = depth_weighted_price(frame, "bid", 2000).iloc[0]
    assert calculate_book_features(frame).iloc[0]["interval_10K"] == round((110 / baseline - 1) * 100, 2)
    for level in range(1, 6):
        frame[f"bid_price_{level}"] = 200
        frame[f"bid_quantity_{level}"] = 10000
    assert np.isnan(calculate_book_features(frame).iloc[0]["interval_10K"])


def test_eligibility_and_future_duration_do_not_cross_days():
    frame = books(("2026-01-05 10:10:00", "2026-01-05 10:11:00", "2026-01-05 10:11:02.500", "2026-01-06 10:11:00", "2026-01-06 10:12:00"))
    frame.loc[4, "trading_phase"] = ""
    result = calculate_book_features(frame)
    assert result["id"].tolist() == ["2", "3", "4"]
    assert result["delta_ms_day"].iloc[0] == 2500
    assert result["delta_ms_day"].iloc[1:].isna().all()


def test_linear_q2_q25_exclude_nonfinite_values():
    values = pd.Series([np.nan, np.inf, -np.inf, 0, 10, 20, 30])
    assert safe_quantile(values, .02) == .6
    assert safe_quantile(values, .25) == 7.5
    assert np.isnan(safe_quantile(pd.Series([np.nan, np.inf]), .02))


def test_stage_priority_strict_thresholds_and_missing_values():
    frame = pd.DataFrame({"distance_bid": [1, 1, 20, 10, np.nan], "distance_ask": [1, 20, 1, 10, np.nan], "distance_bid_hat": [200] * 5, "distance_ask_hat": [200] * 5})
    assert classify_block(frame, (10, 10, 100, 100)).tolist() == ["W", "B", "A", "N", "N"]


def test_observed_trading_days_clock_alignment_and_current_day_history():
    result = classify_book_features(historical_features())
    assert result["stage_ready"].tolist() == [False] * 4 + [True] * 3
    first, second = result.iloc[4], result.iloc[6]
    assert first["rolling_train_start"] == pd.Timestamp("2026-01-02 10:10:00")
    assert first["rolling_train_end"] == pd.Timestamp("2026-01-07 10:10:00")
    assert first["rolling_train_rows"] == 4
    assert first[THRESHOLDS[0]] == .6
    assert first[THRESHOLDS[1]] == 10.6
    assert first[THRESHOLDS[2]] == 107.5
    assert first[THRESHOLDS[3]] == 207.5
    assert first["stage"] == "W"
    assert second["prediction_start"] == pd.Timestamp("2026-01-07 12:10:00")
    assert second["rolling_train_start"] == pd.Timestamp("2026-01-02 12:10:00")
    assert second["rolling_train_rows"] == 5
    assert second[THRESHOLDS[0]] == pytest.approx(-.12)
    assert second["prediction_window_id"] == 2


def test_n_is_distinct_from_not_ready_and_no_history_is_not_fabricated():
    frame = historical_features()
    frame.loc[4:, list(DISTANCES)] = np.nan
    result = classify_book_features(frame)
    assert result.loc[4:, "stage"].eq("N").all()
    assert result.loc[4:, "stage_ready"].all()
    assert result.loc[:3, "stage"].eq("N").all()
    assert not result.loc[:3, "stage_ready"].any()
    frame.loc[:3, list(DISTANCES)] = np.nan
    result = classify_book_features(frame)
    assert not result["stage_ready"].any()


def test_empty_prediction_blocks_do_not_increment_window_id():
    frame = historical_features().iloc[[0, 2, 3, 6]].copy()
    frame.loc[frame.index[-1], "created_at"] = pd.Timestamp("2026-01-07 14:11:00")
    result = classify_book_features(frame)
    assert result.iloc[-1]["prediction_start"] == pd.Timestamp("2026-01-07 14:10:00")
    assert result.iloc[-1]["prediction_window_id"] == 1


@pytest.mark.causal
def test_future_records_cannot_change_existing_thresholds_or_stage():
    frame = historical_features()
    prefix = classify_book_features(frame.iloc[:5])
    full = classify_book_features(frame)
    columns = [*THRESHOLDS, "stage", "stage_ready", "prediction_start", "rolling_train_start", "rolling_train_rows"]
    assert_frame_equal(prefix[columns], full.iloc[:5][columns])


@pytest.mark.causal
def test_duration_is_explicitly_noncausal():
    frame = books(("2026-01-05 10:11:00", "2026-01-05 10:11:05"))
    assert np.isnan(calculate_book_features(frame.iloc[:1]).iloc[0]["delta_ms_day"])
    assert calculate_book_features(frame).iloc[0]["delta_ms_day"] == 5000


@pytest.mark.causal
def test_stage_b_full_block_median_is_explicitly_noncausal():
    frame = calculate_book_features(books(("2026-01-02 10:11:00", "2026-01-05 10:11:00", "2026-01-06 10:11:00", "2026-01-07 10:11:00", "2026-01-07 10:12:00"), quantity=1000000))
    frame["distance_bid"], frame["distance_ask"] = [10, 10, 10, 5, 5], [10, 10, 10, 20, 20]
    frame["distance_bid_hat"], frame["distance_ask_hat"] = 100, [100, 100, 100, 200, 200]
    frame["bid_agg"] = [100, 100, 100, 100, 300]
    prefix, full = classify_book_features(frame.iloc[:4]), classify_book_features(frame)
    assert prefix.iloc[-1]["stage"] == full.iloc[-2]["stage"] == "B"
    assert prefix.iloc[-1]["stage_B_ask_amountK"] == 100
    assert full.iloc[-2]["stage_B_ask_amountK"] == 200


def test_empty_and_filtered_empty_have_complete_output_schema():
    frame = books().iloc[:0]
    exports = {}
    result = calculate_book_stage(frame, debug_sink=lambda name, data: exports.update({name: data.copy()}))
    assert result.empty
    assert {"stage", "stage_ready", "delta_ms_day", *THRESHOLDS} <= set(result)
    assert "prediction_window_id" in exports["rolling_thresholds"]
    frame = books()
    frame["security_status"] = "S"
    assert calculate_book_stage(frame).empty


def test_zero_depth_produces_documented_missing_features():
    result = calculate_book_stage(books(quantity=0))
    assert result["bid_agg"].iloc[0] == 0
    assert result[list(DISTANCES)].isna().all().all()
    assert result["stage"].iloc[0] == "N"
    assert not result["stage_ready"].iloc[0]


@pytest.mark.parametrize("column,value", [("bid_price_1", np.nan), ("ask_price_1", np.inf), ("bid_quantity_1", -1), ("ask_quantity_1", 1.5), ("created_at", pd.NaT)])
def test_invalid_raw_values_fail_explicitly(column, value):
    frame = books()
    if column != "created_at":
        frame[column] = frame[column].astype(float)
    frame.loc[0, column] = value
    with pytest.raises(ValueError):
        calculate_book_stage(frame)


def test_missing_columns_duplicate_ids_and_multiple_securities():
    with pytest.raises(ValueError, match="missing columns"):
        calculate_book_stage(books().drop(columns="ask_price_5"))
    frame = pd.concat([books(), books()], ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        calculate_book_stage(frame)
    frame.loc[1, ["id", "source_id_key", "security_key"]] = ["2", "2", "00000123"]
    with pytest.raises(ValueError, match="one security"):
        calculate_book_stage(frame)


@pytest.mark.parametrize("options", [{"history_days": 0}, {"history_days": True}, {"prediction_hours": 0}, {"distance_quantile": np.nan}, {"distance_hat_quantile": 2}, {"prediction_day_start": "bad"}, {"prediction_day_start": "10:10+02:00"}, {"interval_amounts": (50001,)}, {"interval_amounts": (50000, 50000)}])
def test_invalid_settings(options):
    with pytest.raises((ValueError, TypeError)):
        BookStageSettings(**options)


def test_input_is_unchanged_and_repeat_runs_are_equal():
    frame = books(("2026-01-05 10:11:00", "2026-01-06 10:11:00"))
    before = frame.copy(deep=True)
    assert_frame_equal(calculate_book_stage(frame), calculate_book_stage(frame))
    assert_frame_equal(frame, before)


@pytest.mark.regression
def test_isolated_original_functions_match_without_running_legacy_script():
    path = Path(__file__).resolve().parents[1] / "tests/fixtures/legacy/Book_Stage_original.py"
    names = {"f_bid", "f_ask", "interval_bid", "interval_ask", "interval_10k"}
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(functions) == len(names)
    namespace = {"np": np}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    rng = np.random.default_rng(411)
    frame = pd.concat([books() for _ in range(25)], ignore_index=True)
    for side in ("bid", "ask"):
        for level in range(1, 6):
            frame[f"{side}_price_{level}"] = (5000 - level * 5 if side == "bid" else 5000 + level * 5)
            frame[f"{side}_quantity_{level}"] = rng.integers(0, 10000, len(frame))
        for money in (0, 2000, 10000, 50000, 100000, 160000, 200000):
            expected = frame.apply(lambda row: namespace[f"f_{side}"](row, money), axis=1)
            np.testing.assert_array_equal(depth_weighted_price(frame, side, money), expected)
    frame["id"] = frame["source_id_key"] = [str(number) for number in range(1, len(frame) + 1)]
    result = calculate_book_features(frame)
    for side in ("bid", "ask"):
        for money in (50000, 100000, 160000, 200000):
            expected = frame.apply(lambda row: namespace[f"interval_{side}"](row, money), axis=1)
            np.testing.assert_array_equal(result[f"{side}_interval_{money // 1000}K"], expected)
    np.testing.assert_array_equal(result["interval_10K"], frame.apply(namespace["interval_10k"], axis=1))


def test_comparator_handles_documented_derived_nan_and_exact_labels():
    from tests.reference_tools.validate_reader import compare_frames
    frame = books()
    frame["feature"], frame["stage"] = np.nan, "N"
    report, mismatches = compare_frames(frame, frame.copy(), ["feature", "stage"], input_rows=1, scope="fixture", run_id="test", equal_nan=True, stage="book_stage")
    assert report.iloc[-1]["status"] == "PASS"
    assert mismatches.empty
    other = frame.copy()
    other["stage"] = "A"
    report, mismatches = compare_frames(frame, other, ["feature", "stage"], input_rows=1, scope="fixture", run_id="test", atol=1, equal_nan=True, stage="book_stage")
    assert report.iloc[-1]["status"] == "FAIL"
    assert mismatches.iloc[0]["column"] == "stage"
    other["stage"], other["feature"] = "N", 1
    _, mismatches = compare_frames(frame, other, ["feature"], input_rows=1, scope="fixture", run_id="test", equal_nan=True)
    assert mismatches.iloc[0]["reason"] == "unequal_value"


def test_standalone_adapter_keeps_history_and_protects_outputs(tmp_path):
    import json
    import yaml
    from tests.reference_tools.run_book_stage import run_book_stage
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "tests/fixtures/config/settings.yaml").read_text())
    raw = books(("2026-01-02 10:11:00", "2026-01-05 10:11:00", "2026-01-06 10:11:00", "2026-01-07 10:11:00"))
    raw = raw.drop(columns=["source_id_key", "security_key"])
    raw["security_number"], raw["total_volume"] = "662577", 0
    path = tmp_path / "books.csv"
    raw.to_csv(path, index=False)
    config["paths"].update(books=str(path), deals=str(tmp_path / "unused.csv"), output=str(tmp_path / "outputs"), debug=str(tmp_path / "debug"), logs=str(tmp_path / "logs"))
    config["debug"]["max_rows_per_export"] = 2
    config_path = tmp_path / "settings.yaml"
    config_path.write_text(yaml.safe_dump(config))
    summary = run_book_stage(config_path, start="2026-01-07", debug=True)
    result = pd.read_csv(summary["output_path"])
    assert len(result) == 1
    assert result["stage_ready"].iloc[0]
    assert summary["input_rows"] == 4
    assert len(summary["debug_paths"]) == 3
    for exported in summary["debug_paths"]:
        assert len(pd.read_csv(exported)) <= 2
    assert json.loads(Path(summary["manifest_path"]).read_text())["validation_status"] == "NOT_RUN"
    with pytest.raises(FileExistsError):
        run_book_stage(config_path, output=Path(summary["output_path"]))
    with pytest.raises(ValueError, match="start is after end"):
        run_book_stage(config_path, start="2026-01-07 11:00", end="2026-01-07 10:00")


@pytest.mark.regression
def test_existing_reference_raw_fields_reproduce_features():
    from production.book_stage import LEVEL_COLUMNS
    from tests.reference_tools.validate_book_stage import BASE_COLUMNS
    from tests.reference_tools.validate_reader import compare_frames
    import yaml
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "tests/fixtures/config/settings.yaml").read_text())
    path = root / config["paths"]["reference_stage"]
    if not path.is_file():
        pytest.skip(f"Book Stage reference unavailable: {path}")
    # Reference raw fields are fixtures. This does not replace missing raw history.
    reference = pd.read_csv(path, nrows=257, float_precision="round_trip")
    reference["created_at"] = pd.to_datetime(reference["created_at"], format="mixed")
    reference["source_id_key"] = reference["id"].astype("string")
    reference["security_key"] = reference["security_number"].astype("string").str.zfill(8)
    reference["day"] = pd.to_datetime(reference["day"]).dt.date
    reference["trading_date"] = pd.to_datetime(reference["trading_date"])
    raw_columns = ["id", "source_id_key", "security_key", "created_at", "trading_phase", "security_status", *LEVEL_COLUMNS]
    actual = calculate_book_features(reference[raw_columns]).iloc[:-1]
    report, mismatches = compare_frames(actual, reference.iloc[:-1], BASE_COLUMNS, input_rows=257, scope="Reference raw-field fixture, not full raw-year reproduction", run_id="pytest", equal_nan=True, stage="book_stage")
    assert report.iloc[-1]["status"] == "PASS", mismatches.head(10).to_dict("records")


@pytest.mark.regression
def test_existing_reference_feature_fixture_reproduces_first_prediction_day():
    from tests.reference_tools.validate_book_stage import STAGE_COLUMNS
    from tests.reference_tools.validate_reader import compare_frames
    import yaml
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "tests/fixtures/config/settings.yaml").read_text())
    path = root / config["paths"]["reference_stage"]
    if not path.is_file():
        pytest.skip(f"Book Stage reference unavailable: {path}")
    pieces = []
    dates_as_text = {column: "string" for column in ("created_at", "trading_date", "prediction_start", "prediction_end", "rolling_train_start", "rolling_train_end")}
    for chunk in pd.read_csv(path, chunksize=15000, float_precision="round_trip", dtype=dates_as_text):
        pieces.append(chunk)
        loaded = pd.concat(pieces, ignore_index=True)
        if loaded["trading_date"].nunique() >= 5:
            break
    dates = sorted(loaded["trading_date"].unique())[:4]
    reference = loaded.loc[loaded["trading_date"].isin(dates)].copy().reset_index(drop=True)
    reference["created_at"] = pd.to_datetime(reference["created_at"], format="mixed")
    reference["trading_date"] = pd.to_datetime(reference["trading_date"])
    reference["source_id_key"] = reference["id"].astype("string")
    reference["security_key"] = reference["security_number"].astype("string").str.zfill(8)
    for column in ("prediction_start", "prediction_end", "rolling_train_start", "rolling_train_end"):
        reference[column] = pd.to_datetime(reference[column], format="mixed")
    # Existing features supply controlled history, not fabricated missing raw data.
    actual = classify_book_features(reference)
    columns = [*STAGE_COLUMNS, "prediction_window_id"]
    report, mismatch = compare_frames(actual, reference, columns, input_rows=len(reference), scope="Four complete reference-feature trading dates", run_id="pytest", equal_nan=True, stage="book_stage")
    assert actual["stage_ready"].any()
    assert report.iloc[-1]["status"] == "PASS", mismatch.head(10).to_dict("records")


def test_global_window_counter_is_audited_without_modifying_outputs():
    from tests.reference_tools.validate_book_stage import audit_window_ids
    actual = classify_book_features(historical_features())
    actual = actual.loc[actual["prediction_start"].notna()].copy()
    before = actual.copy(deep=True)
    reference = actual.copy(deep=True)
    reference["prediction_window_id"] += 689
    mapping, context = audit_window_ids(actual, reference)
    assert context["status"] == "CONTEXT_OFFSET"
    assert context["reference_minus_local"] == 689
    assert mapping["affected_rows"].sum() == len(actual)
    assert_frame_equal(actual, before)
    reference.loc[reference.index[0], "prediction_window_id"] += 1
    assert audit_window_ids(actual, reference)[1]["status"] == "FAIL"

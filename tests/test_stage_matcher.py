"""Independent Stage matching examples, frozen regression, and timing audits."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from production.stage_matcher import MatcherSettings, STAGE_COLUMNS, calculate_stage_features, join_stage_features, prepare_stage_books, volume_keys
from tests.reference_tools.validate_stage_matcher import legacy_stage_features


def deals(seconds=(10, 50), volumes=(10, 20)):
    return pd.DataFrame({"created_at": [pd.Timestamp("2026-01-05 10:20") + pd.Timedelta(seconds=value) for value in seconds], "turnover": list(volumes), "security_key": ["00662577"] * len(seconds), "source_id_key": [str(i + 1) for i in range(len(seconds))]})


def books(seconds=(5, 10, 30, 50, 65, 80), stages="NABWNA", volumes=(1, 10, 3, 20, 5, 6)):
    length = len(seconds)
    return pd.DataFrame({"created_at": [pd.Timestamp("2026-01-05 10:20") + pd.Timedelta(seconds=value) for value in seconds], "total_volume": list(volumes), "stage": list(stages), "stage_ready": [True] * length, "security_key": ["00662577"] * length, "security_number": [662577] * length, "source_id_key": [str(i + 100) for i in range(length)]})


def test_legacy_inactive_context_and_clipped_duration_independent_example():
    source, stage = deals(), books()
    before_source, before_stage = source.copy(deep=True), stage.copy(deep=True)
    result, audit = calculate_stage_features(source, stage)
    row = result.iloc[0]
    assert row["stage"] == "AW"
    assert [row[f"Stage_time_{letter}"] for letter in "ABW"] == [40, 0, 10]
    assert [row[f"dummy_{letter}"] for letter in "ABW"] == [1, 0, 1]
    assert audit.iloc[0]["context_only_books"] == 0
    assert audit.iloc[0]["selected_after_minute_end"] == 0
    assert not audit.iloc[0]["legacy_context_lookup_active"]
    assert audit.iloc[0]["matched_deals"] == 2
    pd.testing.assert_frame_equal(source, before_source)
    pd.testing.assert_frame_equal(stage, before_stage)


def test_all_volume_matches_are_kept_even_outside_minute_and_deduplicated():
    result, audit = calculate_stage_features(deals((10, 50), (10, 10)), books((-20, 10, 90), "ABW", (10, 10, 10)))
    assert result.iloc[0]["stage"] == "ABW"
    assert result.iloc[0]["Stage_time_A"] == 10
    assert result.iloc[0]["Stage_time_B"] == 50
    assert result.iloc[0]["Stage_time_W"] == 0
    assert result.iloc[0]["dummy_W"] == 1
    assert audit.iloc[0]["ambiguous_deals"] == 2
    assert audit.iloc[0]["matching_row_links"] == 6
    assert audit.iloc[0]["direct_unique_books"] == 3


def test_unmatched_deals_do_not_activate_the_unreachable_context():
    source = deals((0, 20, 58), (999, 10, 888))
    result, audit = calculate_stage_features(source, books((-9, 20, 49, 50), "ABWN", (1, 10, 3, 4)))
    assert result.iloc[0]["stage"] == "B"
    assert audit.iloc[0]["unmatched_deals"] == 2


def test_equal_timestamps_use_original_prepared_row_identity_for_zero_duration():
    result, _ = calculate_stage_features(deals((10,), (10,)), books((10, 10, 10), "ABW", (10, 10, 10)))
    assert result.iloc[0]["stage"] == "ABW"
    assert result.iloc[0]["Stage_time_A"] == 0
    assert result.iloc[0]["Stage_time_B"] == 0
    assert result.iloc[0]["Stage_time_W"] == 50


def test_readiness_and_cross_security_are_not_historical_filters():
    stage = books((10, 20), "NA", (10, 10))
    stage["stage_ready"] = False
    stage.loc[1, "security_key"] = "00000001"
    result, audit = calculate_stage_features(deals((10,), (10,)), stage)
    assert result.iloc[0]["stage"] == "NA"
    assert audit.iloc[0]["selected_unready_books"] == 2
    assert audit.iloc[0]["cross_security_selected_books"] == 1


def test_date_boundary_prevents_cross_day_matching():
    stage = books((10,), "A", (10,))
    stage["created_at"] += pd.Timedelta(days=1)
    result, audit = calculate_stage_features(deals((10,), (10,)), stage)
    assert result.iloc[0]["stage"] == ""
    assert audit.iloc[0]["unmatched_deals"] == 1


def test_empty_books_are_explicitly_unmatched_with_zero_features():
    result, audit = calculate_stage_features(deals(), books().iloc[:0])
    assert result.iloc[0]["stage"] == ""
    assert result[STAGE_COLUMNS[1:]].eq(0).all().all()
    assert audit.iloc[0]["unmatched_deals"] == 2


def test_fractional_volume_keys_preserve_bankers_rounding():
    assert volume_keys(pd.Series([10, 10., 10.5, 11.5, 0])).tolist() == ["10", "10", "10", "12", "0"]
    result, _ = calculate_stage_features(deals((10,), (10.5,)), books((10,), "A", (10,)))
    assert result.iloc[0]["stage"] == "A"


@pytest.mark.regression
@pytest.mark.parametrize("seed", range(5))
def test_randomized_frozen_regression_with_ties_and_multiple_days(seed):
    rng = np.random.default_rng(seed)
    stage = books(tuple(sorted(rng.integers(-20, 180, 100))), "".join(rng.choice(list("NABW"), 100)), tuple(rng.integers(1, 20, 100)))
    source = deals(tuple(sorted(rng.integers(0, 170, 50))), tuple(rng.integers(1, 25, 50)))
    other_stage, other_source = stage.copy(), source.copy()
    other_stage["created_at"] += pd.Timedelta(days=1)
    other_stage["source_id_key"] = "day2_" + other_stage["source_id_key"]
    other_source["created_at"] += pd.Timedelta(days=1)
    other_source["source_id_key"] = "day2_" + other_source["source_id_key"]
    stage = pd.concat([stage, other_stage], ignore_index=True)
    source = pd.concat([source, other_source], ignore_index=True)
    actual, _ = calculate_stage_features(source, stage)
    expected = legacy_stage_features(source, stage)
    pd.testing.assert_frame_equal(actual[STAGE_COLUMNS], expected, check_exact=True)


@pytest.mark.causal
def test_later_same_volume_book_changes_earlier_sequence_and_duration():
    source = deals((10,), (10,))
    stage = books((10, 40), "AB", (10, 10))
    prefix, _ = calculate_stage_features(source, stage.iloc[:1])
    full, audit = calculate_stage_features(source, stage)
    assert prefix.iloc[0]["stage"] == "A"
    assert full.iloc[0]["stage"] == "AB"
    assert prefix.iloc[0]["Stage_time_A"] == 50
    assert full.iloc[0]["Stage_time_A"] == 30
    assert audit.iloc[0]["latest_selected_book_time"] > source["created_at"].max()


@pytest.mark.causal
def test_book_after_bar_close_changes_a_completed_minute_sequence():
    source = deals((10,), (10,))
    stage = books((10, 90), "AW", (10, 10))
    prefix, _ = calculate_stage_features(source, stage.iloc[:1])
    full, audit = calculate_stage_features(source, stage)
    assert prefix.iloc[0]["dummy_W"] == 0
    assert full.iloc[0]["dummy_W"] == 1
    assert full.iloc[0]["Stage_time_W"] == 0
    assert audit.iloc[0]["selected_after_minute_end"] == 1


@pytest.mark.parametrize("defect", ["missing_deal", "missing_book", "empty_deals", "duplicate_deal", "duplicate_book", "bad_stage", "bad_ready", "bad_time", "timezone", "nan_volume", "negative_volume", "multiple_securities", "unsorted_deals"])
def test_invalid_inputs_fail_explicitly(defect):
    source, stage = deals(), books()
    if defect == "missing_deal": source = source.drop(columns="turnover")
    elif defect == "missing_book": stage = stage.drop(columns="stage")
    elif defect == "empty_deals": source = source.iloc[:0]
    elif defect == "duplicate_deal": source.loc[1, "source_id_key"] = source.loc[0, "source_id_key"]
    elif defect == "duplicate_book": stage.loc[1, "source_id_key"] = stage.loc[0, "source_id_key"]
    elif defect == "bad_stage": stage.loc[0, "stage"] = "X"
    elif defect == "bad_ready": stage["stage_ready"] = "False"
    elif defect == "bad_time": source.loc[0, "created_at"] = pd.NaT
    elif defect == "timezone": stage["created_at"] = stage["created_at"].dt.tz_localize("UTC")
    elif defect == "nan_volume": source["turnover"] = np.nan
    elif defect == "negative_volume": stage.loc[0, "total_volume"] = -1
    elif defect == "multiple_securities": source.loc[0, "security_key"] = "00000001"
    elif defect == "unsorted_deals": source = source.iloc[::-1]
    with pytest.raises(ValueError): calculate_stage_features(source, stage)


@pytest.mark.parametrize("values", [{"match_by_security": True}, {"filter_ready": True}, {"look_forward_last_deal": False}])
def test_unapproved_policy_changes_are_rejected(values):
    with pytest.raises(ValueError): replace(MatcherSettings(), **values)


def test_join_preserves_minute_features_and_rejects_missing_or_duplicate_keys():
    stage, _ = calculate_stage_features(deals(), books())
    minute = stage[["security_key"]].copy()
    minute["z_score"] = 1.23456789
    joined = join_stage_features(minute, stage)
    pd.testing.assert_series_equal(joined["z_score"], minute["z_score"])
    with pytest.raises(ValueError): join_stage_features(joined, stage)
    with pytest.raises(ValueError): join_stage_features(minute, stage.iloc[:0])
    with pytest.raises(ValueError): join_stage_features(minute, pd.concat([stage, stage]))


def test_artifact_adapter_provenance_debug_and_no_overwrite(tmp_path):
    from dataclasses import asdict
    from production.minute_features import MinuteSettings
    from production.minute_features import calculate_minute_features
    from tests.reference_tools.run_stage_matcher import ROOT, run_stage_matcher
    source = deals()
    source["price"], source["qty"], source["jumbo"] = [100., 101.], 1, 0
    source["id"], source["security"] = source["source_id_key"], 662577
    raw = tmp_path / "raw.csv"
    source.drop(columns=["source_id_key", "security_key"]).to_csv(raw, index=False)
    minute_path = tmp_path / "minutes.csv"
    calculate_minute_features(source).to_csv(minute_path)
    manifest = {"security": "00662577", "input_path": str(raw), "output_path": str(minute_path), "requested_start": None, "requested_end": None, "input_source_bytes": raw.stat().st_size, "input_source_mtime_ns": raw.stat().st_mtime_ns, "math_sha256": hashlib.sha256((ROOT / "production/minute_features.py").read_bytes()).hexdigest()}
    minute_manifest = tmp_path / "minute_manifest.json"
    manifest["settings"] = asdict(MinuteSettings())
    minute_manifest.write_text(json.dumps(manifest))
    stage = books()
    stage["id"] = stage["source_id_key"]
    stage_path = tmp_path / "stage.csv"
    stage.to_csv(stage_path, index=False)
    config = yaml.safe_load((ROOT / "tests/fixtures/config/settings.yaml").read_text())
    config["paths"].update({"logs": str(tmp_path / "logs"), "debug": str(tmp_path / "debug")})
    config["debug"]["max_rows_per_export"] = 1
    settings = tmp_path / "settings.yaml"
    settings.write_text(yaml.safe_dump(config))
    output = tmp_path / "joined.csv"
    result = run_stage_matcher(settings, minute_manifest=minute_manifest, stage_book=stage_path, stage_source="reference", output=output, debug=True)
    assert result["output_rows"] == 1
    assert result["stage_source"] == "reference"
    assert result["validation_status"] == "NOT_RUN"
    assert result["live_ready"] is False
    assert all(len(pd.read_csv(path)) == 1 for path in result["debug_paths"])
    before = output.read_bytes()
    with pytest.raises(FileExistsError): run_stage_matcher(settings, minute_manifest=minute_manifest, stage_book=stage_path, stage_source="reference", output=output)
    assert output.read_bytes() == before
    with pytest.raises(ValueError, match="requires its calculation manifest"):
        run_stage_matcher(settings, minute_manifest=minute_manifest, stage_book=stage_path, stage_source="computed", output=tmp_path / "unused.csv")


def test_frozen_context_dictionary_key_type_does_not_match_scalar_lookup():
    stage = books()
    stage["target_date"] = stage["created_at"].dt.normalize()
    keys = {key for key, group in stage.groupby(["target_date"])}
    assert (pd.Timestamp("2026-01-05"),) in keys
    assert pd.Timestamp("2026-01-05") not in keys

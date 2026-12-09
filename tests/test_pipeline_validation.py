"""Pipeline reports distinguish mathematical mismatches from artifact tampering."""
import json

import pandas as pd
import pytest

from tests.reference_tools.pipeline_inputs import fingerprint
from tests.reference_tools.validate_pipeline import validate


def validation_fixture(tmp_path):
    actual, expected = tmp_path / "actual.csv", tmp_path / "expected.csv"
    common = {"security_key": ["00662577"], "target_date": ["2026-01-05"], "event_id": [1]}
    pd.DataFrame({**common, "qty_sum_max": [10]}).to_csv(actual, index=False)
    pd.DataFrame({**common, "qty_sum_max": [20], "Y_agg": [2], "Y_hat": [2]}).to_csv(expected, index=False)
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"security": "00662577", "output_rows": 1, "output_path": str(expected)}))
    manifest = {"run_id": "unit", "security": "00662577", "execution_status": "COMPLETED", "offline_y": False, "stage_artifacts": {"outliers": {"output_path": str(actual), "output_rows": 1, "pipeline_output_sha256": fingerprint(actual, content=True)["sha256"]}}, "artifact_inventory": [fingerprint(actual, content=True)], "input_fingerprints": [], "code_fingerprints": [], "scope": {"start": "2026-01-05", "end": "2026-01-05"}}
    path = tmp_path / "pipeline.json"
    path.write_text(json.dumps(manifest))
    return path, baseline, actual


def test_pipeline_comparison_records_numeric_failure_without_requiring_offline_y(tmp_path):
    path, baseline, _ = validation_fixture(tmp_path)
    result = validate(path, tmp_path / "report", {"outliers": baseline})
    assert result["status"] == "FAIL"
    detail = result["comparison"]["outliers"]
    assert detail["mismatches"] == 1 and detail["max_absolute_difference"] == 10
    assert detail["excluded_offline_target_columns"] == ["Y_agg", "Y_hat"]
    mismatch = pd.read_csv(tmp_path / "report/outliers_mismatches.csv")
    assert mismatch.iloc[0]["column"] == "qty_sum_max"


def test_pipeline_validation_rejects_changed_artifact_before_comparison(tmp_path):
    path, baseline, actual = validation_fixture(tmp_path)
    actual.write_text(actual.read_text().replace(",10", ",11"))
    with pytest.raises(ValueError, match="input changed"):
        validate(path, tmp_path / "report", {"outliers": baseline})
    assert not (tmp_path / "report").exists()

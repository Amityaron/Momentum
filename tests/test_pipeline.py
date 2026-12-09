"""Dependency, failure, coverage, provenance and real adapter integration checks."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from tests.reference_engine.pipeline import PipelineFailure, PipelineStep, execute_pipeline, pipeline_plan
from tests.reference_tools.pipeline_inputs import coverage_table, fingerprint, load_upstream, verify_fingerprints
from tests.reference_tools.run_pipeline import ROOT, run_pipeline, select_scope, stage_adapter, verify_artifact


@pytest.mark.parametrize("source,offline,names", [
    ("computed", False, ["book-stage", "minute-features", "stage-matcher", "outliers"]),
    ("computed", True, ["book-stage", "minute-features", "stage-matcher", "generate-y", "outliers"]),
    ("reference", False, ["minute-features", "stage-matcher", "outliers"]),
    ("reference", True, ["minute-features", "stage-matcher", "generate-y", "outliers"]),
])
def test_dependency_plans_and_results(source, offline, names):
    calls = []
    def run(name, results):
        assert all(previous in results for previous in calls)
        calls.append(name)
        return {"run_id": name, "output_rows": 2}
    results, records = execute_pipeline(pipeline_plan(source, offline), run)
    assert calls == names and list(results) == names
    assert all(record["status"] == "COMPLETED" for record in records)


@pytest.mark.parametrize("position", range(5))
def test_failures_stop_all_dependents_and_keep_completed_records(position):
    calls, events = [], []
    plan = pipeline_plan("computed", True)
    def run(name, results):
        calls.append(name)
        if name == plan[position].name:
            raise OSError("controlled failure")
        return {"manifest_path": name, "output_rows": 1}
    with pytest.raises(PipelineFailure) as caught:
        execute_pipeline(plan, run, lambda message, **values: events.append(message))
    assert calls == [step.name for step in plan[:position + 1]]
    assert caught.value.step == plan[position].name
    assert len(caught.value.records) == position + 1
    assert caught.value.records[-1]["status"] == "FAILED"
    assert events[-1] == "Step failed"


@pytest.mark.parametrize("plan", [
    (PipelineStep("a", ("missing",)),),
    (PipelineStep("a"), PipelineStep("a")),
    (PipelineStep("a", ("b",)), PipelineStep("b")),
])
def test_invalid_plans_fail_before_callbacks(plan):
    with pytest.raises(ValueError):
        execute_pipeline(plan, lambda *_: pytest.fail("Must not execute"))


def test_invalid_result_and_settings():
    with pytest.raises(PipelineFailure):
        execute_pipeline((PipelineStep("a"),), lambda *_: None)
    with pytest.raises(ValueError): pipeline_plan("unspecified")
    with pytest.raises(ValueError): pipeline_plan("computed", 1)


def coverage():
    dates = pd.Series(pd.date_range("2026-01-05", periods=5))
    return coverage_table(dates, dates.iloc[1:4], {dates.iloc[1]}, None, None)


def test_strict_coverage_blocks_missing_dates_and_warmup():
    frame = coverage()
    with pytest.raises(ValueError, match="2 missing dates and 1 warmup"):
        select_scope(frame, False)
    scope = select_scope(frame, True)
    assert scope["start"] == "2026-01-06" and scope["end"] == "2026-01-08"
    assert scope["coverage_status"] == "PARTIAL"
    assert len(scope["missing_book_dates"]) == 2


def test_coverage_rejects_empty_scope_and_internal_holes():
    frame = coverage()
    frame.loc[2, ["eligible_book_rows", "book_date_available", "selected"]] = [0, False, False]
    with pytest.raises(ValueError, match="internal date gaps"): select_scope(frame, True)
    frame["selected"] = False
    with pytest.raises(ValueError, match="No requested"): select_scope(frame, True)


def test_coverage_only_counts_requested_trading_dates():
    dates = pd.Series(pd.date_range("2026-01-05", periods=5))
    frame = coverage_table(dates, dates, {dates.iloc[0]}, "2026-01-07", "2026-01-08")
    assert select_scope(frame, False)["coverage_status"] == "REQUESTED_DATES_COVERED"
    assert frame["requested"].sum() == 2


def test_fingerprint_catches_same_size_content_mutation(tmp_path):
    path = tmp_path / "input.txt"
    path.write_text("abc")
    before = fingerprint(path, content=True)
    verify_fingerprints([before])
    path.write_text("xyz")
    with pytest.raises(ValueError, match="input changed"): verify_fingerprints([before])


def tiny_inputs(tmp_path):
    config = yaml.safe_load((ROOT / "tests/fixtures/config/settings.yaml").read_text())
    dates = pd.date_range("2026-01-05", periods=4)
    books, trades = [], []
    for date in dates:
        for number in range(120):
            timestamp = date + pd.Timedelta(hours=10, minutes=20 + number)
            identity = len(trades) + 1
            row = {"id": str(identity), "created_at": timestamp, "security_number": 662577, "trading_phase": "T", "security_status": "A", "total_volume": identity}
            for level in range(1, 6):
                row.update({f"bid_price_{level}": 110 - 10 * level, f"ask_price_{level}": 100 + 10 * level, f"bid_quantity_{level}": 10000, f"ask_quantity_{level}": 10000})
            books.append(row)
            trades.append({"id": str(identity), "created_at": timestamp + pd.Timedelta(seconds=5), "security": 662577, "price": 100 + number / 10 + np.sin(number), "qty": 1000 if number % 23 == 0 else 10 + number % 7, "turnover": identity, "jumbo": 0})
    book_path, deal_path = tmp_path / "books.csv", tmp_path / "deals.csv"
    pd.DataFrame(books).to_csv(book_path, index=False)
    pd.DataFrame(trades).to_csv(deal_path, index=False)
    config["paths"].update(books=str(book_path), deals=str(deal_path))
    config["offline_y"].update(max_periods=30, top_n_windows=2)
    config["debug"]["max_rows_per_export"] = 7
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.mark.parametrize("offline", [False, True])
def test_real_pipeline_adapters_preserve_inputs_and_deterministic_outputs(tmp_path, offline):
    config_path = tiny_inputs(tmp_path)
    protected = [fingerprint(path, content=True) for path in (tmp_path / "books.csv", tmp_path / "deals.csv", config_path)]
    runs = [run_pipeline(config_path, output=tmp_path / f"run{number}", allow_partial=True, offline_y=offline, debug=True) for number in (1, 2)]
    assert runs[0]["execution_status"] == "COMPLETED"
    assert runs[0]["scope"]["warmup_dates"] == ["2026-01-05", "2026-01-06", "2026-01-07"]
    assert runs[0]["stage_artifacts"]["outliers"]["pipeline_output_sha256"] == runs[1]["stage_artifacts"]["outliers"]["pipeline_output_sha256"]
    assert ("generate-y" in runs[0]["stage_artifacts"]) is offline
    for run in runs:
        events = pd.read_csv(run["output_path"])
        assert ("Y_agg" in events) is offline
        assert run["validation_status"] == "NOT_RUN" and run["live_ready"] is False
        assert all(len(pd.read_csv(path)) <= 7 for artifact in run["stage_artifacts"].values() for path in artifact["debug_paths"])
        verify_fingerprints(run["artifact_inventory"])
    verify_fingerprints(protected)
    with pytest.raises(FileExistsError): run_pipeline(config_path, output=tmp_path / "run1", allow_partial=True)


def test_real_preflight_failure_is_logged_without_running_stages(tmp_path, monkeypatch):
    config_path = tiny_inputs(tmp_path)
    monkeypatch.setattr("tests.reference_tools.run_pipeline.stage_adapter", lambda _: pytest.fail("No feature stage should run"))
    with pytest.raises(ValueError, match="warmup dates"):
        run_pipeline(config_path, output=tmp_path / "blocked")
    manifest = json.loads((tmp_path / "blocked/pipeline_summary.json").read_text())
    assert manifest["execution_status"] == "FAILED" and manifest["steps"] == []
    assert (tmp_path / "blocked/coverage.csv").is_file()


def test_real_step_failure_preserves_artifacts_and_logs(tmp_path, monkeypatch):
    config_path = tiny_inputs(tmp_path)
    original = stage_adapter
    def adapter(name):
        if name == "minute-features":
            def fail(*args, **kwargs):
                raise RuntimeError("deliberate minute failure")
            return fail
        return original(name)
    monkeypatch.setattr("tests.reference_tools.run_pipeline.stage_adapter", adapter)
    with pytest.raises(PipelineFailure):
        run_pipeline(config_path, output=tmp_path / "failed", allow_partial=True)
    manifest = json.loads((tmp_path / "failed/pipeline_summary.json").read_text())
    assert manifest["failed_step"] == "minute-features"
    assert manifest["steps"][0]["status"] == "COMPLETED"
    assert Path(manifest["steps"][0]["manifest_path"]).is_file()
    assert not (tmp_path / "failed/artifacts/stage-matcher").exists()


def test_default_pipeline_import_does_not_load_offline_target_modules():
    code = "import sys\nimport tests.reference_tools.run_pipeline\nassert 'production.generate_y' not in sys.modules\nassert 'production.trend_windows' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)




@pytest.mark.parametrize("defect", ["security", "hash", "manifest_rows", "missing_manifest"])
def test_invalid_stage_artifact_fails_before_dependency_use(tmp_path, defect):
    output = tmp_path / "result.csv"
    output.write_text("a\n1\n")
    path = tmp_path / "manifest.json"
    result = {"security": "00662577", "output_rows": 1, "output_path": str(output), "run_id": "unit", "manifest_path": str(path)}
    path.write_text(json.dumps(result))
    if defect == "security": result["security"] = "00000001"
    elif defect == "hash": result["output_sha256"] = "invalid"
    elif defect == "manifest_rows": result["output_rows"] = 2
    elif defect == "missing_manifest": path.unlink()
    with pytest.raises(ValueError): verify_artifact(result, "00662577")


def test_reuse_rejects_wrong_security_or_math(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"security": "00000001", "math_sha256": "invalid"}))
    with pytest.raises(ValueError, match="incompatible"): load_upstream(path, "minute_features", "00662577")


def test_date_restricted_run_preserves_full_minute_fit_scope(tmp_path):
    config_path = tiny_inputs(tmp_path)
    result = run_pipeline(config_path, output=tmp_path / "restricted", start="2026-01-08", end="2026-01-08")
    minute = json.loads(Path(result["stage_artifacts"]["minute-features"]["manifest_path"]).read_text())
    matched = json.loads(Path(result["stage_artifacts"]["stage-matcher"]["manifest_path"]).read_text())
    assert minute["output_rows"] == 480
    assert minute["requested_start"] is None and minute["requested_end"] is None
    assert matched["output_rows"] == 120
    assert result["scope"]["coverage_status"] == "REQUESTED_DATES_COVERED"


def test_real_reuse_keeps_stage_outputs_and_rejects_modified_settings(tmp_path):
    config_path = tiny_inputs(tmp_path)
    original = run_pipeline(config_path, output=tmp_path / "original", allow_partial=True)
    kwargs = {"minute_manifest": Path(original["stage_artifacts"]["minute-features"]["manifest_path"]), "stage_manifest": Path(original["stage_artifacts"]["book-stage"]["manifest_path"])}
    reused = run_pipeline(config_path, output=tmp_path / "reused", allow_partial=True, **kwargs)
    assert reused["stage_artifacts"]["book-stage"]["reused"] is True
    assert reused["stage_artifacts"]["minute-features"]["reused"] is True
    assert reused["stage_artifacts"]["outliers"]["pipeline_output_sha256"] == original["stage_artifacts"]["outliers"]["pipeline_output_sha256"]
    config = yaml.safe_load(config_path.read_text())
    config["minute"]["rolling_vwap_rows"] = 61
    config_path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="settings differ"):
        run_pipeline(config_path, output=tmp_path / "invalid", allow_partial=True, **kwargs)


def test_reference_fixture_mode_skips_book_calculation_and_retains_provenance(tmp_path):
    config_path = tiny_inputs(tmp_path)
    original = run_pipeline(config_path, output=tmp_path / "computed", allow_partial=True)
    result = run_pipeline(config_path, output=tmp_path / "reference", stage_source="reference", stage_book=Path(original["stage_artifacts"]["book-stage"]["output_path"]), minute_manifest=Path(original["stage_artifacts"]["minute-features"]["manifest_path"]), start="2026-01-08", end="2026-01-08")
    assert "book-stage" not in result["stage_artifacts"]
    assert result["stage_source"] == "reference"
    assert result["scope"]["selected_dates"] == 1

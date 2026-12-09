"""Strict pipeline-to-standalone comparisons with immutable provenance reports."""
import argparse
import json
from pathlib import Path

import pandas as pd

from tests.reference_tools.pipeline_inputs import fingerprint, verify_fingerprints
from tests.reference_tools.run_pipeline import write_json
from tests.reference_tools.run_stage_matcher import file_sha256
from tests.reference_tools.validate_minute_features import comparison_keys
from tests.reference_tools.validate_outliers import event_keys
from tests.reference_tools.validate_reader import compare_frames


def read_minutes(path: Path, security: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"security_key": "string", "stage": "string", "target_date": "string"}, float_precision="round_trip")
    frame["created_at"] = pd.to_datetime(frame["created_at"], format="ISO8601")
    if "target_date" in frame:
        frame["target_date"] = pd.to_datetime(frame["target_date"], format="ISO8601")
    if "stage" in frame:
        frame["stage"] = frame["stage"].fillna("")
    return comparison_keys(frame, security)


def keyed_output(name: str, path: Path, security: str) -> pd.DataFrame:
    if name == "outliers":
        return event_keys(pd.read_csv(path, dtype={"security_key": "string"}, float_precision="round_trip"), security)
    return read_minutes(path, security)


def validate(manifest_path: Path, report_dir: Path, baselines: dict[str, Path]) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["execution_status"] != "COMPLETED":
        raise ValueError("Cannot validate an incomplete or failed pipeline")
    if set(baselines) != set(manifest["stage_artifacts"]):
        raise ValueError("Provide exactly one baseline manifest for every pipeline stage")
    verify_fingerprints(manifest["artifact_inventory"])
    verify_fingerprints(manifest["input_fingerprints"])
    verify_fingerprints(manifest["code_fingerprints"])
    report_dir.mkdir(parents=True, exist_ok=False)
    summaries, provenance = {}, {}
    for name, artifact in manifest["stage_artifacts"].items():
        baseline_path = baselines[name]
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        if baseline["security"] != manifest["security"]:
            raise ValueError("Baseline security differs from pipeline security")
        expected, actual_path = Path(baseline["output_path"]), Path(artifact["output_path"])
        provenance[name] = {"manifest": fingerprint(baseline_path, content=True), "output": fingerprint(expected, content=True)}
        if "output_sha256" in baseline and baseline["output_sha256"] != provenance[name]["output"]["sha256"]:
            raise ValueError("Standalone baseline changed since generation")
        if file_sha256(actual_path) != artifact["pipeline_output_sha256"]:
            raise ValueError("Pipeline stage output changed since execution")
        if name == "book-stage":
            equal = file_sha256(actual_path) == provenance[name]["output"]["sha256"]
            row = {"stage": name, "scope": "entire_standalone_book_csv_bytes", "status": "PASS" if equal else "FAIL", "output_rows": artifact["output_rows"], "reference_rows": baseline["output_rows"], "numeric_tolerance": 0}
            pd.DataFrame([row]).to_csv(report_dir / f"{name}_validation.csv", index=False, mode="x")
            pd.DataFrame([] if equal else [{"reason": "different_csv_bytes"}], columns=["reason"]).to_csv(report_dir / f"{name}_mismatches.csv", index=False, mode="x")
            summaries[name] = row
            continue
        actual = keyed_output(name, actual_path, manifest["security"])
        reference = keyed_output(name, expected, manifest["security"])
        if name != "minute-features":
            reference = reference.loc[reference["created_at"].dt.normalize().between(pd.Timestamp(manifest["scope"]["start"]), pd.Timestamp(manifest["scope"]["end"]))]
        excluded = []
        if name == "outliers" and not manifest["offline_y"]:
            excluded = [column for column in ("Y_agg", "Y_hat") if column in reference and column not in actual]
            reference = reference.drop(columns=excluded)
        columns = sorted((set(actual) | set(reference)) - {"security_key", "source_id_key", "created_at"})
        validation, mismatches = compare_frames(actual, reference, columns, input_rows=artifact["output_rows"], scope="standalone_artifact_on_pipeline_scope", run_id=manifest["run_id"], stage=name, equal_nan=True)
        validation.to_csv(report_dir / f"{name}_validation.csv", index=False, mode="x")
        mismatches.to_csv(report_dir / f"{name}_mismatches.csv", index=False, mode="x")
        final = validation.iloc[-1]
        summaries[name] = {"status": final["status"], "output_rows": len(actual), "reference_rows": len(reference), "missing_rows": int(final["missing_rows"]), "extra_rows": int(final["extra_rows"]), "compared_columns": len(columns), "mismatches": len(mismatches), "excluded_offline_target_columns": excluded, "max_absolute_difference": float(final["max_absolute_difference"])}
    summary = {"run_id": manifest["run_id"], "comparison": summaries, "baseline_provenance": provenance, "status": "PASS" if all(value["status"] == "PASS" for value in summaries.values()) else "FAIL", "scope": manifest["scope"], "atol": 0, "rtol": 0, "comparison_kind": "Pipeline wiring versus standalone artifacts, not a new saved-reference or causal acceptance", "live_ready": False, "saved_reference_differences": "Previously reported precision and Stage warmup failures remain unchanged"}
    write_json(report_dir / "summary.json", summary)
    return summary



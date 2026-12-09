"""Compare computed Book Stage artifacts with the existing historical reference.

Warm-up history and global window-counter context are reported explicitly.
Configured numeric tolerances remain diagnostic until approved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

from production.book_stage import DATE_COLUMNS, DISTANCES, THRESHOLDS
from tests.reference_tools.run_book_stage import ROOT, _path
from tests.reference_tools.validate_reader import KEYS, compare_frames

BASE_COLUMNS = (
    [f"V_{side}_{level}" for side in ("bid", "ask") for level in range(1, 6)]
    + [f"{side}_interval_{amount}K" for amount in (50, 100, 160, 200) for side in ("bid", "ask")]
    + ["interval_10K", "day", "delta_ms_day", "bid_agg", "ask_agg", "bid_spread", "ask_spread", *DISTANCES, "trading_date"]
)
STAGE_COLUMNS = ["stage", "stage_ready", *DATE_COLUMNS, "rolling_train_rows", *THRESHOLDS, "stage_B_ask_amountK", "stage_B_dynamic_ask_interval"]
ALL_COLUMNS = [*BASE_COLUMNS, *STAGE_COLUMNS, "prediction_window_id"]


def _parse(data: pd.DataFrame) -> pd.DataFrame:
    for column in ("created_at", "trading_date", *DATE_COLUMNS):
        data[column] = pd.to_datetime(data[column], format="mixed", errors="raise")
    data["day"] = pd.to_datetime(data["day"], format="mixed", errors="raise").dt.date
    ready = data["stage_ready"].astype("string")
    if not ready.isin(["True", "False"]).all():
        raise ValueError("Reference or computed stage_ready contains invalid values")
    data["stage_ready"] = ready.eq("True").to_numpy(dtype=bool)
    return data


def read_reference(path: Path, manifest: dict) -> tuple[pd.DataFrame, int]:
    low = pd.Timestamp(manifest["input_min_timestamp"])
    high = pd.Timestamp(manifest["input_max_timestamp"])
    if manifest["requested_start"] != "None":
        low = max(low, pd.Timestamp(manifest["requested_start"]))
    pieces, rows = [], 0
    columns = ["id", "security_number", "created_at", *ALL_COLUMNS]
    dtypes = {column: "string" for column in ("id", "security_number", "created_at", "day", "trading_date", "stage", "stage_ready", *DATE_COLUMNS)}
    for chunk in pd.read_csv(path, usecols=columns, dtype=dtypes, chunksize=150000, float_precision="round_trip"):
        rows += len(chunk)
        timestamp = pd.to_datetime(chunk["created_at"], format="mixed", errors="raise")
        security = chunk["security_number"].astype("int64").astype("string").str.zfill(8)
        selected = chunk.loc[security.eq(manifest["security"]) & timestamp.between(low, high)].copy()
        selected["source_id_key"] = selected["id"].astype("int64").astype("string")
        selected["security_key"] = manifest["security"]
        pieces.append(selected)
    return _parse(pd.concat(pieces, ignore_index=True)), rows


def audit_window_ids(actual: pd.DataFrame, reference: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    left, right = actual.set_index(KEYS), reference.set_index(KEYS)
    common = left.index.intersection(right.index, sort=False)
    values = pd.DataFrame({"local_window_id": left.loc[common, "prediction_window_id"], "reference_window_id": right.loc[common, "prediction_window_id"], "prediction_start": left.loc[common, "prediction_start"]})
    mapping = values.groupby(["local_window_id", "reference_window_id", "prediction_start"], dropna=False).size().rename("affected_rows").reset_index()
    mapping["reference_minus_local"] = mapping["reference_window_id"] - mapping["local_window_id"]
    bijective = mapping.groupby("local_window_id")["reference_window_id"].nunique().le(1).all() and mapping.groupby("reference_window_id")["local_window_id"].nunique().le(1).all()
    constant = len(mapping) > 0 and mapping["reference_minus_local"].nunique() == 1
    status = "CONTEXT_OFFSET" if bijective and constant else "FAIL"
    if constant and mapping["reference_minus_local"].iloc[0] == 0:
        status = "PASS"
    return mapping, {"status": status, "windows": len(mapping), "one_to_one": bool(bijective), "constant_offset": bool(constant), "reference_minus_local": float(mapping["reference_minus_local"].iloc[0]) if constant else None, "note": "Output IDs remain local. Reference IDs are never copied into the result."}


def _warmup_context(actual: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    fields = [*KEYS, "stage", "stage_ready", "prediction_window_id", "rolling_train_start"]
    context = actual.loc[actual["prediction_start"].isna(), fields].copy()
    expected = reference[fields].rename(columns={column: f"reference_{column}" for column in fields if column not in KEYS})
    context = context.merge(expected, on=KEYS, how="left", validate="one_to_one")
    context["reason"] = "Earlier raw Book trading days unavailable. Classification and thresholds not comparable."
    return context


def validate(manifest_path: Path, config_path: Path, directory: Path) -> dict:
    started = perf_counter()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    actual_path = Path(manifest["output_path"])
    reference_path = _path(config["paths"]["reference_stage"])
    if hashlib.sha256((ROOT / "production/book_stage.py").read_bytes()).hexdigest() != manifest["math_sha256"]:
        raise ValueError("Computed Book Stage artifact belongs to a different mathematical implementation")
    before = {path: (path.stat().st_size, path.stat().st_mtime_ns) for path in (actual_path, reference_path, Path(manifest["input_path"]))}
    directory.mkdir(parents=True, exist_ok=False)
    text_columns = [*KEYS, "day", "trading_date", "stage", "stage_ready", *DATE_COLUMNS]
    actual = pd.read_csv(actual_path, usecols=[*KEYS, *ALL_COLUMNS], dtype={key: "string" for key in text_columns}, float_precision="round_trip")
    actual = _parse(actual)
    if actual.empty:
        raise ValueError("No eligible computed Books exist for reference validation")
    reference, full_reference_rows = read_reference(reference_path, manifest)
    if reference.duplicated(KEYS).any() or actual.duplicated(KEYS).any():
        raise ValueError("Duplicate comparison identifiers in computed or reference Books")
    print(f"Loaded {len(actual)} computed and {len(reference)} scoped reference Books", flush=True)
    run_id = manifest["run_id"]
    arguments = {"input_rows": manifest["input_rows"], "run_id": run_id, "equal_nan": True, "stage": "book_stage"}
    base_report, base_mismatch = compare_frames(actual, reference, BASE_COLUMNS, scope="Book features, available raw interval", **arguments)
    base_report["comparison"] = "book_features"
    base_mismatch["comparison"] = "book_features"
    print(f"Book feature strict status: {base_report.iloc[-1]['status']}", flush=True)
    supported = actual.loc[actual["prediction_start"].notna()]
    if supported.empty:
        raise ValueError("No local prediction windows are available, classification validation is BLOCKED")
    first = supported["prediction_start"].min()
    scoped_reference = reference.loc[reference["created_at"].ge(first)]
    stage_report, stage_mismatch = compare_frames(supported, scoped_reference, STAGE_COLUMNS, scope="Classification with available three-day history", **arguments)
    stage_report["comparison"] = "supported_classification"
    stage_mismatch["comparison"] = "supported_classification"
    mapping, window_summary = audit_window_ids(supported, scoped_reference)
    context = _warmup_context(actual, reference)
    report = pd.concat([base_report, stage_report], ignore_index=True)
    report["coverage_status"] = "SUBSET_ONLY"
    report["available_start"], report["available_end"] = manifest["input_min_timestamp"], manifest["input_max_timestamp"]
    report["requested_start"], report["requested_end"] = manifest["requested_start"], manifest["requested_end"]
    report["full_reference_rows"] = full_reference_rows
    mismatch = pd.concat([base_mismatch, stage_mismatch], ignore_index=True)
    atol, rtol = config["comparison"]["absolute_tolerance"], config["comparison"]["relative_tolerance"]
    reference_numeric = pd.to_numeric(mismatch["reference"], errors="coerce")
    mismatch["within_proposed_tolerance"] = mismatch["absolute_difference"].notna() & mismatch["absolute_difference"].le(atol + rtol * reference_numeric.abs())
    strict_status = "PASS" if mismatch.empty and window_summary["status"] != "FAIL" else "FAIL"
    summary = {"run_id": run_id, "manifest": str(manifest_path), "actual_path": str(actual_path), "reference_path": str(reference_path), "input_rows": manifest["input_rows"], "output_rows": len(actual), "scoped_reference_rows": len(reference), "full_reference_rows": full_reference_rows, "reference_rows_outside_raw_scope": full_reference_rows - len(reference), "base_features_status": base_report.iloc[-1]["status"], "supported_classification_status": stage_report.iloc[-1]["status"], "supported_rows": len(supported), "warmup_rows": len(context), "strict_math_status": strict_status, "mismatch_records": len(mismatch), "within_proposed_tolerance": int(mismatch["within_proposed_tolerance"].sum()), "proposed_atol": atol, "proposed_rtol": rtol, "proposed_tolerances_used_for_acceptance": False, "window_id_context": window_summary, "full_history_status": "BLOCKED", "coverage_reason": "Missing earlier raw Books and initial three-day warm-up context", "not_compared_as_reproduced": ["Classification during local warm-up", "Global prediction window counter", "Reference rows outside available raw interval"], "unreferenced_additional_features": ["bid_weighted_price", "ask_weighted_price"], "future_dependencies": manifest["statistics"]["future_dependencies"], "original_file_metadata_unchanged": all((path.stat().st_size, path.stat().st_mtime_ns) == state for path, state in before.items()), "duration_seconds": perf_counter() - started}
    overall = {column: None for column in report.columns}
    overall.update(run_id=run_id, security=manifest["security"], stage="book_stage", scope="Full reference year", input_rows=manifest["input_rows"], output_rows=len(actual), reference_rows=full_reference_rows, matched_rows=len(reference), missing_rows=full_reference_rows - len(reference), extra_rows=int(base_report.iloc[-1]["extra_rows"]), duplicate_identifiers=0, compared_columns=json.dumps(ALL_COLUMNS), status="BLOCKED", comparison="full_history", coverage_status="INCOMPLETE_RAW_HISTORY", full_reference_rows=full_reference_rows)
    report = report.astype(object)
    report.loc[len(report)] = overall
    report.to_csv(directory / "book_stage_validation.csv", index=False, mode="x")
    mismatch.to_csv(directory / "book_stage_mismatches.csv", index=False, mode="x")
    context.to_csv(directory / "warmup_context.csv", index=False, mode="x")
    mapping.to_csv(directory / "prediction_window_context.csv", index=False, mode="x")
    with (directory / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "tests/fixtures/config/settings.yaml")
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = validate(args.manifest, args.config, args.report_dir)
    return 0 if summary["strict_math_status"] == "PASS" and summary["original_file_metadata_unchanged"] else 1



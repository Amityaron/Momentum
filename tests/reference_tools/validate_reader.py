"""Phase 1 raw-reader regression and historical source-projection reports.

The historical projection compares existing fields only. It does not calculate
Book Stage features or validate the Stage algorithm.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import yaml

from production.data_reader import BOOK_NUMERIC, DEAL_NUMERIC, CsvDataReader, DataValidationError

ROOT = Path(__file__).resolve().parents[2]
KEYS = ["security_key", "source_id_key", "created_at"]
MISMATCH_COLUMNS = [*KEYS, "column", "actual", "reference", "absolute_difference", "relative_difference", "reason"]


def _mismatches(frame: pd.DataFrame, reason: str, side: str) -> list[dict]:
    return [{**{key: row[key] for key in KEYS}, "column": "__row__", "actual": side if side == "actual" else None, "reference": side if side == "reference" else None, "reason": reason} for row in frame.to_dict("records")]


def compare_frames(actual: pd.DataFrame, reference: pd.DataFrame, columns: list[str], *, input_rows: int, scope: str, run_id: str, atol: float = 0.0, rtol: float = 0.0, equal_nan: bool = False, stage: str = "data_reader") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare every keyed row. Defaults retain the Phase 1 strict input policy."""
    duplicate_count = int(actual.duplicated(KEYS, keep=False).sum() + reference.duplicated(KEYS, keep=False).sum())
    security = actual["security_key"].iloc[0] if len(actual) else reference["security_key"].iloc[0] if len(reference) else None
    base = {"run_id": run_id, "security": security, "stage": stage, "scope": scope, "input_rows": input_rows, "output_rows": len(actual), "reference_rows": len(reference), "duplicate_identifiers": duplicate_count, "atol": atol, "rtol": rtol}
    mismatches: list[dict] = []
    if duplicate_count:
        for data, side in [(actual, "actual"), (reference, "reference")]:
            mismatches += _mismatches(data.loc[data.duplicated(KEYS, keep=False), KEYS], "duplicate_comparison_key", side)
        row = {**base, "compared_columns": json.dumps(columns), "matched_rows": 0, "missing_rows": None, "extra_rows": None, "status": "FAIL", "reason": "Duplicate comparison keys prevent one-to-one alignment"}
        return pd.DataFrame([row]), pd.DataFrame(mismatches).reindex(columns=MISMATCH_COLUMNS)
    left, right = actual.set_index(KEYS), reference.set_index(KEYS)
    common = left.index.intersection(right.index, sort=False)
    missing = right.index.difference(left.index, sort=False)
    extra = left.index.difference(right.index, sort=False)
    mismatches += _mismatches(missing.to_frame(index=False), "missing_actual_row", "reference")
    mismatches += _mismatches(extra.to_frame(index=False), "extra_actual_row", "actual")
    base.update(matched_rows=len(common), missing_rows=len(missing), extra_rows=len(extra))
    reports = []
    for column in columns:
        row = {**base, "compared_columns": column, "actual_missing_values": 0, "reference_missing_values": 0, "exact_matches": 0, "exact_compared": len(common), "numeric_matches": 0, "numeric_compared": 0, "max_absolute_difference": 0.0, "max_relative_difference": 0.0, "unexpected_label_differences": 0}
        if column not in left or column not in right:
            row.update(status="FAIL", reason="missing_compared_column")
            mismatches.append({"column": column, "reason": "missing_compared_column", "actual": column in left, "reference": column in right})
            reports.append(row)
            continue
        a, b = left.loc[common, column], right.loc[common, column]
        row["actual_missing_values"] = int((left[column].isna() | left[column].eq("")).sum())
        row["reference_missing_values"] = int((right[column].isna() | right[column].eq("")).sum())
        exact = (a.eq(b) | (a.isna() & b.isna())).fillna(False)
        absolute = np.zeros(len(common))
        relative = np.zeros(len(common))
        numeric = pd.api.types.is_numeric_dtype(a.dtype) and pd.api.types.is_numeric_dtype(b.dtype)
        if numeric:
            av, bv = a.to_numpy(dtype=float, na_value=np.nan), b.to_numpy(dtype=float, na_value=np.nan)
            finite = np.isfinite(av) & np.isfinite(bv)
            paired_nan = np.isnan(av) & np.isnan(bv) & equal_nan
            equal = (finite & (np.abs(av - bv) <= atol + rtol * np.abs(bv))) | paired_nan
            if atol == 0 and rtol == 0:
                equal = (finite & exact.to_numpy(dtype=bool)) | paired_nan
            absolute = np.abs(av - bv)
            if pd.api.types.is_integer_dtype(a.dtype) and pd.api.types.is_integer_dtype(b.dtype) and ((np.abs(av) >= 2**53).any() or (np.abs(bv) >= 2**53).any()):
                absolute = np.asarray(abs(a.astype(object) - b.astype(object)), dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                relative = np.where(bv == 0, np.where(absolute == 0, 0, np.inf), absolute / np.abs(bv))
            row.update(numeric_matches=int(equal.sum()), numeric_compared=len(common), max_absolute_difference=float(np.nanmax(absolute)) if len(common) and not np.isnan(absolute).all() else 0.0, max_relative_difference=float(np.nanmax(relative)) if len(common) and not np.isnan(relative).all() else 0.0)
            exact &= finite | paired_nan
        else:
            equal = exact.to_numpy(dtype=bool)
            row["unexpected_label_differences"] = int((~equal).sum())
        row["exact_matches"] = int(exact.sum())
        row["exact_match_percentage"] = 100 * int(exact.sum()) / len(common) if len(common) else None
        row["numeric_match_percentage"] = 100 * row["numeric_matches"] / row["numeric_compared"] if row["numeric_compared"] else None
        row["status"] = "PASS" if np.asarray(equal).all() and not len(missing) and not len(extra) else "FAIL"
        bad = np.flatnonzero(~np.asarray(equal, dtype=bool))
        for position in bad:
            mismatches.append({**dict(zip(KEYS, common[position])), "column": column, "actual": a.iloc[position], "reference": b.iloc[position], "absolute_difference": absolute[position] if numeric else None, "relative_difference": relative[position] if numeric else None, "reason": "unequal_value"})
        reports.append(row)
    report = pd.DataFrame(reports)
    overall = {**base, "compared_columns": json.dumps(columns), "status": "PASS" if not mismatches else "FAIL"}
    for field in ("actual_missing_values", "reference_missing_values", "exact_matches", "exact_compared", "numeric_matches", "numeric_compared", "unexpected_label_differences"):
        overall[field] = int(report[field].sum()) if field in report else 0
    for prefix in ("exact", "numeric"):
        overall[f"{prefix}_match_percentage"] = 100 * overall[f"{prefix}_matches"] / overall[f"{prefix}_compared"] if overall[f"{prefix}_compared"] else None
    for field in ("max_absolute_difference", "max_relative_difference"):
        overall[field] = float(report[field].max()) if field in report and len(report) else 0.0
    return pd.concat([report, pd.DataFrame([overall])], ignore_index=True), pd.DataFrame(mismatches).reindex(columns=MISMATCH_COLUMNS)


def independent_raw(path: Path, security_column: str, security: str, start: str | None, end: str | None) -> pd.DataFrame:
    """Independent raw parse for the known supplied CSVs, not a reader fallback."""
    data = pd.read_csv(path, dtype="string", keep_default_na=False)
    for column in BOOK_NUMERIC if security_column == "security_number" else DEAL_NUMERIC:
        integer = "quantity" in column or column in ("qty", "total_volume", "jumbo")
        data[column] = data[column].astype("int64" if integer else "float64")
    data["source_id_key"] = data["id"].astype("int64").astype("string")
    data["security_key"] = data[security_column].astype("int64").astype("string").str.zfill(8)
    data["created_at"] = pd.to_datetime(data["created_at"], format="mixed")
    mask = data["security_key"].eq(security)
    if start:
        mask &= data["created_at"].ge(pd.Timestamp(start))
    if end:
        upper = pd.Timestamp(end)
        if len(end) == 10:
            upper += pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        mask &= data["created_at"].le(upper)
    return data.loc[mask].reset_index(drop=True)


def stage_projection(path: Path, books: pd.DataFrame, security: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Scope existing raw fields to available Book time coverage and legacy filters."""
    if books.empty:
        raise ValueError("Cannot define historical source projection without Books")
    low, high = books["created_at"].min(), books["created_at"].max()
    dates = set(books["created_at"].dt.normalize())
    columns = ["id", "security_number", "created_at", *BOOK_NUMERIC]
    chunks, total = [], 0
    for chunk in pd.read_csv(path, usecols=columns, dtype={"id": "string", "security_number": "string"}, chunksize=150000):
        total += len(chunk)
        chunk["created_at"] = pd.to_datetime(chunk["created_at"], format="mixed", errors="raise")
        chunk["security_key"] = chunk["security_number"].astype("int64").astype("string").str.zfill(8)
        mask = chunk["security_key"].eq(security) & chunk["created_at"].between(low, high) & chunk["created_at"].dt.normalize().isin(dates)
        chunks.append(chunk.loc[mask])
    reference = pd.concat(chunks, ignore_index=True)
    reference["source_id_key"] = reference["id"].astype("int64").astype("string")
    selected = books.loc[books["security_status"].eq("A") & books["trading_phase"].eq("T") & books["created_at"].dt.time.gt(pd.Timestamp("10:10").time())]
    return selected, reference, {"full_reference_rows": total, "reference_rows_outside_available_book_scope": total - len(reference), "available_start": str(low), "available_end": str(high), "scope": "Available raw Book dates/timestamps after legacy Book filters, no Stage calculations", "full_history_status": "BLOCKED", "reason": "Missing raw Books outside available interval and missing earlier warm-up history"}


def _save_report(directory: Path, stem: str, validation: pd.DataFrame, mismatches: pd.DataFrame) -> None:
    validation.to_csv(directory / f"{stem}_validation.csv", index=False, mode="x")
    mismatches.to_csv(directory / f"{stem}_mismatches.csv", index=False, mode="x")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "tests/fixtures/config/settings.yaml")
    parser.add_argument("--report-dir", type=Path, required=True, help="New directory, existing directories are protected")
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if settings["reader"]["duplicate_policy"] != "error" or settings["reader"]["invalid_required_value_policy"] != "error" or settings["reader"]["timestamp_column"] != "created_at" or settings["reader"].get("category_missing_policy") != "preserve_and_warn":
        raise ValueError("Only strict validation and created_at processing are implemented")
    paths = {name: Path(value) if Path(value).is_absolute() else ROOT / value for name, value in settings["paths"].items()}
    for name in ("books", "deals", "reference_stage", "reference_minute", "reference_outliers"):
        if not paths[name].is_file():
            raise FileNotFoundError(f"Configured input is missing: {name} {paths[name]}")
    args.report_dir.mkdir(parents=True, exist_ok=False)
    paths["logs"].mkdir(parents=True, exist_ok=True)
    run_id, started = uuid4().hex, perf_counter()
    logger = logging.getLogger("reader_validation")
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(paths["logs"] / f"reader_validation_{run_id}.jsonl", mode="x", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    summary = {"run_id": run_id, "started_at": datetime.now(timezone.utc).isoformat(), "security": settings["security"], "datasets": {}, "full_history_status": "BLOCKED"}
    before = {name: (path.stat().st_size, path.stat().st_mtime_ns) for name, path in paths.items() if name in ("books", "deals", "reference_stage", "reference_minute", "reference_outliers")}
    reader = CsvDataReader(paths["books"], paths["deals"], paths["debug"] if settings["debug"]["enabled"] else None, settings["debug"]["max_rows_per_export"])
    start, end = settings["processing"]["start"], settings["processing"]["end"]
    start, end = str(start) if start is not None else None, str(end) if end is not None else None
    validations, mismatch_frames, dates = [], [], {}
    failed = False
    try:
        for kind, security_column in [("books", "security_number"), ("deals", "security")]:
            stage_start = perf_counter()
            try:
                actual = getattr(reader, f"read_{kind}")(settings["security"], start=start, end=end)
            except DataValidationError as exc:
                exc.issues.to_csv(args.report_dir / f"{kind}_source_issues.csv", index=False, mode="x")
                raise
            reference = independent_raw(paths[kind], security_column, settings["security"], start, end)
            columns = [column for column in reference if column not in KEYS]
            validation, mismatches = compare_frames(actual, reference, columns, input_rows=actual.attrs["reader"]["input_rows"], scope=f"{kind}: raw CSV I/O parity", run_id=run_id)
            validation["dataset"] = kind
            validation["coverage_status"] = "COMPLETE_FOR_CONFIGURED_RAW_FILE"
            validation["requested_start"], validation["requested_end"] = start, end
            validation["available_start"], validation["available_end"] = str(actual["created_at"].min()), str(actual["created_at"].max())
            mismatch_frames.append(mismatches.assign(dataset=kind))
            validations.append(validation)
            status = validation.iloc[-1]["status"]
            failed |= status != "PASS"
            dates[kind] = set(actual["created_at"].dt.strftime("%Y-%m-%d"))
            repeated = getattr(reader, f"read_{kind}")(settings["security"], start=start, end=end)
            pd.testing.assert_frame_equal(actual, repeated)
            del repeated, reference
            details = {"run_id": run_id, "module": "data_reader", "dataset": kind, "security": settings["security"], "input_rows": actual.attrs["reader"]["input_rows"], "output_rows": len(actual), "status": status, "repeat_read_equal": True, "duplicate_identifiers": 0, "required_invalid_values": 0, "duration_seconds": perf_counter() - stage_start}
            summary["datasets"][kind] = details
            logger.info(json.dumps(details))
            print(json.dumps(details), flush=True)
            if kind == "books":
                warning_rows = actual.loc[actual["trading_phase"].str.strip().eq("") | actual["security_status"].str.strip().eq(""), [*KEYS, "id", "trading_phase", "security_status"]]
                warning_rows.to_csv(args.report_dir / "books_category_warnings.csv", index=False, mode="x")
                summary["book_category_warnings"] = {"retained_selected_rows": len(warning_rows), "source_counts": actual.attrs["reader"]["missing_source_categories"], "policy": "Preserved, downstream Book Stage eligibility filter remains responsible"}
                selected, historical, coverage = stage_projection(paths["reference_stage"], actual, settings["security"])
                projected, disagreements = compare_frames(selected, historical, list(BOOK_NUMERIC), input_rows=len(actual), scope="Historical Stage raw-field projection only", run_id=run_id)
                projected["coverage_status"] = "SUBSET_ONLY"
                projected["available_start"], projected["available_end"] = coverage["available_start"], coverage["available_end"]
                _save_report(args.report_dir, "reader_stage_reference", projected, disagreements)
                summary["historical_stage_projection"] = {**coverage, "subset_status": projected.iloc[-1]["status"], "matched_rows": int(projected.iloc[-1]["matched_rows"]), "missing_rows": int(projected.iloc[-1]["missing_rows"]) if pd.notna(projected.iloc[-1]["missing_rows"]) else None, "extra_rows": int(projected.iloc[-1]["extra_rows"]) if pd.notna(projected.iloc[-1]["extra_rows"]) else None, "mismatch_records": len(disagreements)}
                del selected, historical, projected, disagreements
            del actual
        _save_report(args.report_dir, "data_reader", pd.concat(validations, ignore_index=True), pd.concat(mismatch_frames, ignore_index=True))
        summary["shared_dates"] = sorted(dates["books"] & dates["deals"])
        summary["book_only_dates"] = sorted(dates["books"] - dates["deals"])
        summary["deal_only_dates"] = sorted(dates["deals"] - dates["books"])
        summary["reader_status"] = "FAIL" if failed else "PASS"
    except Exception as exc:
        summary.update(reader_status="FAIL", error=f"{type(exc).__name__}: {exc}")
        logger.error(json.dumps({"run_id": run_id, "error": summary["error"]}))
        raise
    finally:
        summary["original_file_metadata_unchanged"] = all((paths[name].stat().st_size, paths[name].stat().st_mtime_ns) == original for name, original in before.items())
        summary["completed_at"] = datetime.now(timezone.utc).isoformat()
        summary["duration_seconds"] = perf_counter() - started
        with (args.report_dir / "summary.json").open("x", encoding="utf-8") as output:
            json.dump(summary, output, indent=2)
            output.write("\n")
        logger.info(json.dumps({"run_id": run_id, "completed_at": summary["completed_at"], "reader_status": summary.get("reader_status"), "duration_seconds": summary["duration_seconds"], "output_path": str(args.report_dir)}))
        logger.removeHandler(handler)
        handler.close()
    return 1 if failed or not summary["original_file_metadata_unchanged"] else 0



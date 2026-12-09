"""Frozen Stage-matcher fixtures and keyed historical artifact comparisons."""
import argparse
import ast
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from production.stage_matcher import STAGE_COLUMNS
from tests.reference_tools.run_minute_features import ROOT
from tests.reference_tools.validate_minute_features import comparison_keys
from tests.reference_tools.validate_reader import compare_frames


def legacy_stage_features(deals: pd.DataFrame, books: pd.DataFrame) -> pd.DataFrame:
    """Run only frozen matching function definitions with in-memory artifact I/O."""
    tree = ast.parse((ROOT / "tests/fixtures/legacy/GenerateYwithBooks_original.py").read_text(encoding="utf-8-sig"))
    names = {"_normalize_int_like_key", "load_and_prepare_stage_book", "_make_match_key", "_make_day_context_key", "build_stage_lookups", "_empty_stage_minute_features", "calculate_stage_time_seconds_for_minute", "build_stage_sequence_for_minute", "build_minute_stage_sequences"}
    module = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[])
    if len(module.body) != len(names):
        raise RuntimeError("Frozen Stage matching definitions are missing")
    pandas_api = SimpleNamespace(**{name: getattr(pd, name) for name in dir(pd) if not name.startswith("__")})
    pandas_api.read_csv = lambda path: books.copy(deep=True)
    namespace = {"pd": pandas_api, "np": np, "USE_STAGE_BOOK": True, "MATCH_STAGE_BY_SECURITY": False, "FILTER_ONLY_STAGE_READY": False, "STAGE_LOOK_FORWARD_FOR_LAST_DEAL": True, "VALID_STAGE_VALUES": {"N", "B", "A", "W"}, "DEAL_TURNOVER_COL": "turnover", "DEAL_SECURITY_COL": "security", "STAGE_BOOK_TIME_COL": "created_at", "STAGE_BOOK_TOTAL_VOLUME_COL": "total_volume", "STAGE_BOOK_STAGE_COL": "stage", "STAGE_BOOK_SECURITY_COL": "security_number", "STAGE_BOOK_READY_COL": "stage_ready"}
    exec(compile(module, "frozen_stage_matcher_definitions", "exec"), namespace)
    fixture = deals.copy()
    fixture["target_date"] = fixture["created_at"].dt.normalize()
    with redirect_stdout(io.StringIO()):
        prepared = namespace["load_and_prepare_stage_book"]("fixture")
        return namespace["build_minute_stage_sequences"](fixture, prepared)


def validate(manifest_path: Path, report_dir: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if hashlib.sha256((ROOT / "production/stage_matcher.py").read_bytes()).hexdigest() != manifest["math_sha256"]:
        raise ValueError("Stage matcher mathematics changed since artifact generation")
    if hashlib.sha256(Path(manifest["output_path"]).read_bytes()).hexdigest() != manifest["output_sha256"]:
        raise ValueError("Stage minute output changed since generation")
    report_dir.mkdir(parents=True, exist_ok=False)
    actual = pd.read_csv(manifest["output_path"], dtype={"security_key": "string", "stage": "string"}, keep_default_na=False, float_precision="round_trip")
    actual["created_at"] = pd.to_datetime(actual["created_at"], format="ISO8601")
    reference = pd.read_csv(manifest["reference_minute_path"], usecols=["time", *STAGE_COLUMNS], dtype={"stage": "string"}, keep_default_na=False, float_precision="round_trip").rename(columns={"time": "created_at"})
    reference["created_at"] = pd.to_datetime(reference["created_at"], format="%d/%m/%Y %H:%M")
    full_reference_rows = len(reference)
    for bound, operation in ((manifest["requested_start"], "ge"), (manifest["requested_end"], "le")):
        if bound is not None:
            reference = reference.loc[getattr(reference["created_at"].dt.normalize(), operation)(pd.Timestamp(bound))]
    audit = pd.read_csv(manifest["audit_path"], dtype={"security_key": "string"})
    audit["created_at"] = pd.to_datetime(audit["created_at"], format="ISO8601")
    actual = comparison_keys(actual, manifest["security"])
    reference = comparison_keys(reference, manifest["security"])
    summaries = {}
    scopes = [("all_requested_minutes", actual, reference)]
    if manifest["stage_source"] == "computed":
        # Unavailable history remains blocked even when unmatched output is empty.
        supported = audit.loc[audit["selected_unready_books"].eq(0) & audit["selected_books"].gt(0), ["security_key", "created_at"]]
        scopes.append(("selected_ready_book_minutes", actual.merge(supported, on=["security_key", "created_at"], validate="one_to_one"), reference.merge(supported, on=["security_key", "created_at"], validate="one_to_one")))
        audit.loc[~audit["created_at"].isin(supported["created_at"])].to_csv(report_dir / "unsupported_minute_context.csv", index=False, mode="x")
    for scope, left, right in scopes:
        validation, mismatches = compare_frames(left, right, STAGE_COLUMNS, input_rows=manifest["input_rows"], scope=scope, run_id=manifest["run_id"], stage="stage_matcher")
        validation["stage_source"] = manifest["stage_source"]
        validation.to_csv(report_dir / f"{scope}_validation.csv", index=False, mode="x")
        mismatches.to_csv(report_dir / f"{scope}_mismatches.csv", index=False, mode="x")
        summaries[scope] = {"status": validation.iloc[-1]["status"], "output_rows": len(left), "reference_rows": len(right), "mismatches": len(mismatches), "missing_rows": int(validation.iloc[-1]["missing_rows"]), "extra_rows": int(validation.iloc[-1]["extra_rows"])}
    durations = actual[["Stage_time_A", "Stage_time_B", "Stage_time_W"]].sum(axis=1)
    summary = {"run_id": manifest["run_id"], "stage_source": manifest["stage_source"], "comparison": summaries, "full_reference_rows": full_reference_rows, "atol": 0, "rtol": 0, "max_total_extreme_seconds": float(durations.max()), "negative_duration_rows": int(actual[["Stage_time_A", "Stage_time_B", "Stage_time_W"]].lt(0).any(axis=1).sum()), "full_history_status": "REFERENCE_FIXTURE_ONLY" if manifest["stage_source"] == "reference" else "BLOCKED_MISSING_RAW_BOOK_HISTORY", "statistics": manifest["statistics"], "live_ready": False}
    with (report_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    return summary



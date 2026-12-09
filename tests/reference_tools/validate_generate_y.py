"""Strict offline target comparison and isolated frozen label function fixtures."""
import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from production.generate_y import LABEL_COLUMNS
from production.trend_windows import LabelSettings
from tests.reference_tools.run_generate_y import ROOT, label_math_hashes
from tests.reference_tools.run_stage_matcher import file_sha256
from tests.reference_tools.validate_minute_features import comparison_keys
from tests.reference_tools.validate_reader import compare_frames


def legacy_namespace(settings: LabelSettings | None = None) -> dict:
    """Load definitions only. No legacy top-level I/O, imports, plots, or models."""
    settings = settings or LabelSettings()
    names = {"mann_kendall_search_windows", "get_best_trend_windows", "adjust_best_trend_windows_to_extreme", "add_f1_f2_counts_to_windows", "build_marker_points", "fill_best_trend_windows_gaps", "get_y_value", "assign_y_in_range", "create_y_for_day", "process_one_day"}
    tree = ast.parse((ROOT / "tests/fixtures/legacy/GenerateYwithBooks_original.py").read_text(encoding="utf-8-sig"))
    selected = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[])
    if len(selected.body) != len(names):
        raise RuntimeError("Frozen offline label functions are missing")
    namespace = {"pd": pd, "np": np, "kendalltau": kendalltau, "min_periods": settings.min_periods, "max_periods": settings.max_periods, "alpha": settings.alpha, "min_abs_tau": settings.min_abs_tau, "min_abs_change_pct": settings.min_abs_change_pct, "top_n_best_windows": settings.top_n_windows, "ADJUST_TREND_END_TO_EXTREME": settings.adjust_end_to_extreme, "TREND_END_ADJUST_PRICE_COL": "vwap_1m", "MIN_ADJUSTED_WINDOW_POINTS": settings.min_adjusted_window_points, "KEEP_ORIGINAL_WINDOW_IF_ADJUSTED_TOO_SHORT": True, "FILL_UNCLASSIFIED_Y_WITH_ZERO": True}
    exec(compile(selected, "frozen_offline_label_definitions", "exec"), namespace)
    return namespace


def validate(manifest_path: Path, report_dir: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest["offline_only"] or manifest["math_hashes"] != label_math_hashes():
        raise ValueError("Offline mathematics changed or output is not marked offline")
    if file_sha256(Path(manifest["output_path"])) != manifest["output_sha256"]:
        raise ValueError("Offline label output changed since generation")
    report_dir.mkdir(parents=True, exist_ok=False)
    actual = pd.read_csv(manifest["output_path"], dtype={"security_key": "string", "target_date": "string"}, float_precision="round_trip")
    actual["created_at"] = pd.to_datetime(actual["created_at"], format="ISO8601")
    reference = pd.read_csv(manifest["reference_path"], usecols=["time", *LABEL_COLUMNS], dtype={"target_date": "string"}, float_precision="round_trip").rename(columns={"time": "created_at"})
    reference["created_at"] = pd.to_datetime(reference["created_at"], format="%d/%m/%Y %H:%M")
    for data, date_format in ((actual, "%Y-%m-%d"), (reference, "%d/%m/%Y")):
        data["target_date"] = pd.to_datetime(data["target_date"], format=date_format).dt.strftime("%Y-%m-%d").fillna("")
    full_reference_rows = len(reference)
    # Scope by the upstream artifact's explicit date coverage, retaining gaps.
    upstream = json.loads(Path(manifest["input_manifest"]).read_text(encoding="utf-8"))
    bounds = {"start": manifest["requested_start"] or upstream.get("requested_start"), "end": manifest["requested_end"] or upstream.get("requested_end")}
    for name, operation in (("start", "ge"), ("end", "le")):
        if bounds[name] is not None:
            reference = reference.loc[getattr(reference["created_at"].dt.normalize(), operation)(pd.Timestamp(bounds[name]))]
    validation, mismatches = compare_frames(comparison_keys(actual, manifest["security"]), comparison_keys(reference, manifest["security"]), LABEL_COLUMNS, input_rows=manifest["input_rows"], scope="offline_Y_and_daily_markers", run_id=manifest["run_id"], stage="generate_y", equal_nan=True)
    validation["offline_only"] = True
    validation["stage_source"] = manifest["stage_source"]
    validation.to_csv(report_dir / "generate_y_validation.csv", index=False, mode="x")
    mismatches.to_csv(report_dir / "generate_y_mismatches.csv", index=False, mode="x")
    summary = {"run_id": manifest["run_id"], "status": validation.iloc[-1]["status"], "offline_only": True, "stage_source": manifest["stage_source"], "output_rows": len(actual), "reference_rows": len(reference), "full_reference_rows": full_reference_rows, "mismatches": len(mismatches), "missing_rows": int(validation.iloc[-1]["missing_rows"]), "extra_rows": int(validation.iloc[-1]["extra_rows"]), "atol": 0, "rtol": 0, "live_ready": False, "full_year_raw_book_reconstruction": "BLOCKED_MISSING_HISTORY", "label_counts": manifest["label_counts"]}
    with (report_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    return summary



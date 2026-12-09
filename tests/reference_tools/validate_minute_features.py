"""Strict keyed minute comparisons against isolated legacy code and saved CSV."""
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

from production.minute_features import FEATURE_COLUMNS
from tests.reference_tools.validate_reader import compare_frames

ROOT = Path(__file__).resolve().parents[2]


def legacy_minute_features(source: Path | pd.DataFrame, *, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Execute only two frozen function definitions, with Book matching disabled.

    No top-level legacy code, Y calculation, model imports, or writes execute.
    DataFrame input supports isolated fixtures. Path input independently reads CSV.
    """
    tree = ast.parse((ROOT / "tests/fixtures/legacy/GenerateYwithBooks_original.py").read_text(encoding="utf-8-sig"))
    names = {"filter_trading_hours", "load_and_prepare_minute_data"}
    selected = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[])
    if len(selected.body) != 2:
        raise RuntimeError("Frozen legacy minute definitions are missing")
    pandas_api = pd
    if isinstance(source, pd.DataFrame):
        pandas_api = SimpleNamespace(**{name: getattr(pd, name) for name in dir(pd) if not name.startswith("__")})
        pandas_api.read_csv = lambda path: source.copy(deep=True)
    namespace = {
        "pd": pandas_api, "np": np, "USE_STAGE_BOOK": False, "display": lambda value: None,
        "RULE_CHANGE_DATE": pd.Timestamp("2026-01-01"),
        "SESSION_START_BEFORE": "10:20", "SESSION_END_BEFORE": "17:00",
        "SESSION_START_MON_THU_AFTER": "10:20", "SESSION_END_MON_THU_AFTER": "17:00",
        "SESSION_START_FRI_AFTER": "10:20", "SESSION_END_FRI_AFTER": "13:30",
    }
    exec(compile(selected, "frozen_legacy_minute_definitions", "exec"), namespace)
    with redirect_stdout(io.StringIO()):
        return namespace["load_and_prepare_minute_data"](str(source) if isinstance(source, Path) else "fixture", start_date=start, end_date=end)[FEATURE_COLUMNS]


def comparison_keys(frame: pd.DataFrame, security: str) -> pd.DataFrame:
    """Adapt security/minute keys to the existing generic comparator schema.

    source_id_key is a comparison-only minute token, never a transaction ID.
    """
    result = frame.copy()
    if "security_key" in result and not result["security_key"].eq(security).all():
        raise ValueError("Comparison security does not match the output security")
    result["security_key"] = security
    result["source_id_key"] = result["created_at"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    return result


def validate(manifest_path: Path, report_dir: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["math_sha256"] != hashlib.sha256((ROOT / "production/minute_features.py").read_bytes()).hexdigest():
        raise ValueError("Minute mathematics changed since the output was generated")
    source = Path(manifest["input_path"])
    stat = source.stat()
    if (stat.st_size, stat.st_mtime_ns) != (manifest["input_source_bytes"], manifest["input_source_mtime_ns"]):
        raise ValueError("Raw Deals metadata changed since processing")
    # Frozen baseline implements exactly these settings, no alternative formulas.
    from dataclasses import asdict
    from production.minute_features import MinuteSettings
    defaults = json.loads(json.dumps(asdict(MinuteSettings())))
    if manifest["settings"] != defaults:
        raise ValueError("Frozen legacy comparison requires the original default settings")
    report_dir.mkdir(parents=True, exist_ok=False)
    actual = pd.read_csv(manifest["output_path"], dtype={"security_key": "string"}, float_precision="round_trip")
    actual["created_at"] = pd.to_datetime(actual["created_at"], format="ISO8601")
    actual = comparison_keys(actual, manifest["security"])
    baseline = legacy_minute_features(source, start=manifest["requested_start"], end=manifest["requested_end"])
    baseline = comparison_keys(baseline.reset_index(), manifest["security"])
    saved = pd.read_csv(manifest["reference_path"], usecols=["time", *FEATURE_COLUMNS], float_precision="round_trip")
    saved = saved.rename(columns={"time": "created_at"})
    saved["created_at"] = pd.to_datetime(saved["created_at"], format="%d/%m/%Y %H:%M")
    full_reference_rows = len(saved)
    if manifest["requested_start"] is not None:
        saved = saved.loc[saved["created_at"].dt.normalize().ge(pd.Timestamp(manifest["requested_start"]))]
    if manifest["requested_end"] is not None:
        saved = saved.loc[saved["created_at"].dt.normalize().le(pd.Timestamp(manifest["requested_end"]))]
    saved = comparison_keys(saved, manifest["security"])
    summaries = {}
    for label, reference in (("isolated_legacy", baseline), ("saved_reference", saved)):
        validation, mismatches = compare_frames(actual, reference, FEATURE_COLUMNS, input_rows=manifest["input_rows"], scope=label, run_id=manifest["run_id"], equal_nan=True, stage="minute_features")
        for name, value in {
            "requested_start": manifest["requested_start"], "requested_end": manifest["requested_end"],
            "available_start": manifest["output_min_timestamp"], "available_end": manifest["output_max_timestamp"],
            "coverage_status": "FULL_SUPPLIED_DEALS" if manifest["requested_start"] is None and manifest["requested_end"] is None else "SELECTED_DATES",
        }.items():
            validation[name] = value
        validation.to_csv(report_dir / f"{label}_validation.csv", index=False, mode="x")
        mismatches.to_csv(report_dir / f"{label}_mismatches.csv", index=False, mode="x")
        summaries[label] = {"status": validation.iloc[-1]["status"], "reference_rows": len(reference), "mismatches": len(mismatches), "missing_rows": int(validation.iloc[-1]["missing_rows"]), "extra_rows": int(validation.iloc[-1]["extra_rows"]), "max_absolute_difference": float(validation.iloc[-1]["max_absolute_difference"])}
    summary = {"run_id": manifest["run_id"], "manifest_path": str(manifest_path), "output_rows": len(actual), "full_saved_reference_rows": full_reference_rows, "comparison": summaries, "atol": 0, "rtol": 0, "equal_nan": True, "tolerances_approved": False, "stage_and_y_compared": False, "scope_note": "Saved reference z-score may use a different full-dataset scope for subset runs", "source_metadata_unchanged": (source.stat().st_size, source.stat().st_mtime_ns) == (stat.st_size, stat.st_mtime_ns), "output_sha256": hashlib.sha256(Path(manifest["output_path"]).read_bytes()).hexdigest(), "legacy_source_sha256": hashlib.sha256((ROOT / "tests/fixtures/legacy/GenerateYwithBooks_original.py").read_bytes()).hexdigest()}
    with (report_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = validate(args.manifest, args.report_dir)
    print(json.dumps(summary, indent=2))
    return 0 if all(result["status"] == "PASS" for result in summary["comparison"].values()) else 1



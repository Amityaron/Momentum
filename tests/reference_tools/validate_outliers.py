"""Keyed event comparisons and isolated frozen statistical/aggregation oracles."""
import argparse
import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from production.outliers import OutlierSettings
from production.event_features import TIME_COLUMNS
from tests.reference_tools.run_outliers import ROOT, event_math_hashes, read_event_input
from tests.reference_tools.run_stage_matcher import file_sha256
from tests.reference_tools.validate_reader import compare_frames


def legacy_namespace(settings: OutlierSettings | None = None) -> tuple[dict, ast.Module]:
    settings = settings or OutlierSettings()
    names = {"add_rolling_2h_thresholds_volume_diff_vwap", "detect_volume_move_events_one_day", "bool_or", "dummy_or_int", "aggregate_y", "add_price_by_time"}
    tree = ast.parse((ROOT / "tests/fixtures/legacy/outliers_original.py").read_text(encoding="utf-8-sig"))
    functions = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[])
    if len(functions.body) != len(names):
        raise RuntimeError("Frozen event function definitions are missing")
    # Only the frozen pure aggregation block. The export at line 1975 is excluded.
    nodes = [node for node in tree.body if node.lineno >= 1111 and node.end_lineno <= 1944 and isinstance(node, (ast.Assign, ast.For, ast.If))]
    block = ast.Module(body=nodes, type_ignores=[])
    for node in ast.walk(block):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"to_csv", "read_csv", "to_excel", "read_sql", "fit", "predict"}:
            raise RuntimeError("Frozen aggregation selection contains forbidden I/O or model calls")
    if not nodes or nodes[0].lineno != 1111 or nodes[-1].end_lineno != 1944:
        raise RuntimeError("Frozen aggregation boundaries changed")
    namespace = {"pd": pd, "np": np, "display": lambda value: None, "VOL_ROLLING_WINDOW": settings.rolling_window, "VOL_Q_LEVEL": settings.volume_quantile, "DIFF_ROLLING_WINDOW": settings.rolling_window, "DIFF_Q_LOW": settings.movement_quantiles[0], "DIFF_Q_HIGH": settings.movement_quantiles[1], "VWAP_SLOPE_ROLLING_WINDOW": settings.rolling_window, "VWAP_SLOPE_Q_LOW": settings.movement_quantiles[0], "VWAP_SLOPE_Q_HIGH": settings.movement_quantiles[1], "Z_LOW_THRESHOLD": settings.z_low, "Z_HIGH_THRESHOLD": settings.z_high, "LOOKBACK_MINUTES": settings.lookback_minutes, "LOOKFORWARD_MINUTES": settings.lookforward_minutes, "IGNORE_CURRENT_MINUTE": settings.ignore_current_minute}
    exec(compile(functions, "frozen_event_function_definitions", "exec"), namespace)
    return namespace, block


def legacy_events(minutes: pd.DataFrame, settings: OutlierSettings | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run frozen pure blocks, never the exploratory script or original exports."""
    settings = settings or OutlierSettings()
    if "Y" not in minutes:
        raise ValueError("Frozen aggregate oracle requires its original labeled input")
    if settings.price_offset_minutes != 2 or settings.price_tolerance_minutes != 1:
        raise ValueError("Frozen price oracle requires the original two/one-minute settings")
    namespace, block = legacy_namespace(settings)
    data = minutes.reset_index().rename(columns={"created_at": "time"})
    if "target_date" not in data:
        data["target_date"] = data["time"].dt.normalize()
    data["target_date"] = pd.to_datetime(data["target_date"]).dt.normalize()
    data = data.dropna(subset=["target_date", "Y"]).copy()
    dates = data.groupby("target_date").size()
    data = data.loc[data["target_date"].isin(dates[dates.ge(settings.min_rows_per_date)].index)]
    data = data.dropna(subset=["time", "target_date", "qty_sum", "price_1m", "diff", "z_score", "vwap_slope_1m"]).copy().sort_values(["target_date", "time"]).reset_index(drop=True)
    thresholds = namespace["add_rolling_2h_thresholds_volume_diff_vwap"](data)
    parts = [namespace["detect_volume_move_events_one_day"](group) for _, group in thresholds.groupby("target_date", sort=True)]
    rows = pd.concat(parts).sort_values(["target_date", "time"]).reset_index(drop=True)
    namespace["event_result_df"] = rows
    namespace["event_area_df"] = rows.loc[rows["event_area"]].copy()
    with redirect_stdout(io.StringIO()):
        exec(compile(block, "frozen_pure_event_aggregation", "exec"), namespace)
    events = namespace["event_agg_df"].copy()
    events.insert(0, "security_key", str(minutes["security_key"].iloc[0]))
    return rows, events


def event_keys(frame: pd.DataFrame, security: str) -> pd.DataFrame:
    result = frame.copy()
    if "security_key" in result and not result["security_key"].eq(security).all():
        raise ValueError("Unexpected event comparison security")
    result["security_key"] = security
    result["target_date"] = pd.to_datetime(result["target_date"], format="ISO8601")
    for column in TIME_COLUMNS:
        if column in result:
            result[column] = pd.to_datetime(result[column], format="ISO8601")
    result["source_id_key"] = result["event_id"].astype("Int64").astype("string")
    result["created_at"] = result["target_date"]
    for column in ("move_outlier_reason_first", "stage_dummy_signal_first"):
        if column in result:
            result[column] = result[column].fillna("")
    return result


def validate(manifest_path: Path, report_dir: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["math_hashes"] != event_math_hashes() or file_sha256(Path(manifest["output_path"])) != manifest["output_sha256"]:
        raise ValueError("Event mathematics or output changed since generation")
    settings = dict(manifest["settings"])
    settings["movement_quantiles"] = tuple(settings["movement_quantiles"])
    settings = OutlierSettings(**settings)
    report_dir.mkdir(parents=True, exist_ok=False)
    actual = event_keys(pd.read_csv(manifest["output_path"], dtype={"security_key": "string"}, float_precision="round_trip"), manifest["security"])
    reference = pd.read_csv(manifest["reference_path"], float_precision="round_trip")
    reference = event_keys(reference, manifest["security"])
    full_reference_rows = len(reference)
    lower, upper = pd.Timestamp(manifest["input_min_time"]).normalize(), pd.Timestamp(manifest["input_max_time"]).normalize()
    reference = reference.loc[reference["target_date"].between(lower, upper)]
    minutes = read_event_input(Path(manifest["input_path"]), manifest["security"], reference=manifest["input_kind"] == "reference_fixture")
    minutes = minutes.loc[(minutes.index.normalize() >= lower) & (minutes.index.normalize() <= upper)]
    _, frozen = legacy_events(minutes, settings)
    frozen = event_keys(frozen, manifest["security"])
    summaries = {}
    for scope, right in (("isolated_legacy", frozen), ("saved_reference", reference)):
        columns = [name for name in right.columns if name not in {"security_key", "source_id_key", "created_at"}]
        validation, mismatches = compare_frames(actual, right, columns, input_rows=manifest["input_rows"], scope=scope, run_id=manifest["run_id"], stage="outliers", equal_nan=True)
        validation["input_kind"] = manifest["input_kind"]
        validation.to_csv(report_dir / f"{scope}_validation.csv", index=False, mode="x")
        mismatches.to_csv(report_dir / f"{scope}_mismatches.csv", index=False, mode="x")
        summaries[scope] = {"status": validation.iloc[-1]["status"], "output_rows": len(actual), "reference_rows": len(right), "missing_rows": int(validation.iloc[-1]["missing_rows"]), "extra_rows": int(validation.iloc[-1]["extra_rows"]), "mismatches": len(mismatches), "max_absolute_difference": float(validation.iloc[-1]["max_absolute_difference"])}
    summary = {"run_id": manifest["run_id"], "input_kind": manifest["input_kind"], "stage_source": manifest["stage_source"], "comparison": summaries, "full_reference_events": full_reference_rows, "atol": 0, "rtol": 0, "live_ready": False, "fully_overwritten_candidates": manifest["fully_overwritten_candidates"], "full_year_raw_book_reconstruction": "BLOCKED_MISSING_HISTORY"}
    with (report_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    return summary



"""Book Stage file/configuration adapter. Calculations live in production.book_stage."""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import pandas as pd
import yaml

from production.book_stage import BookStageSettings, calculate_book_stage
from production.data_reader import CsvDataReader, normalize_security

ROOT = Path(__file__).resolve().parents[2]


def _path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def settings_from_config(config: dict) -> BookStageSettings:
    values, session = config["stage"], config["trading_session"]
    if values["priority"] != ["W", "B", "A", "N"]:
        raise ValueError("Only the approved W > B > A > N priority is implemented")
    return BookStageSettings(
        history_days=values["historical_days"], prediction_hours=values["prediction_hours"],
        prediction_day_start=values["prediction_day_start"], book_after=session["book_after"],
        active_phase=session["book_phase"], active_status=session["book_status"],
        distance_quantile=values["distance_quantile"], distance_hat_quantile=values["distance_hat_quantile"],
        interval_amounts=tuple(values["interval_amounts"]),
    )


def run_book_stage(config_path: Path, *, security: str | None = None, start: str | None = None, end: str | None = None, output: Path | None = None, debug: bool = False) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
    math_path = ROOT / "production/book_stage.py"
    math_hash = hashlib.sha256(math_path.read_bytes()).hexdigest()
    settings = settings_from_config(config)
    reader_policy = {"duplicate_policy": "error", "invalid_required_value_policy": "error", "category_missing_policy": "preserve_and_warn", "timestamp_column": "created_at"}
    if config["reader"] != reader_policy:
        raise ValueError("The configured reader policies are not supported")
    security = normalize_security(security or config["security"])
    start = start if start is not None else config["processing"]["start"]
    end = end if end is not None else config["processing"]["end"]
    lower = pd.Timestamp(start) if start is not None else None
    if lower is not None and (pd.isna(lower) or lower.tzinfo is not None):
        raise ValueError("Processing start must be a valid timezone-naive timestamp")
    upper = pd.Timestamp(end) if end is not None else None
    if upper is not None and (pd.isna(upper) or upper.tzinfo is not None):
        raise ValueError("Processing end must be a valid timezone-naive timestamp")
    if upper is not None and isinstance(end, str) and len(end) == 10:
        upper += pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("Processing start is after end")
    run_id, started = uuid4().hex, perf_counter()
    output = output or _path(config["paths"]["output"]) / "stage" / run_id / f"df_Stage_Book{security}.csv"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite Book Stage output: {output}")
    log_dir = _path(config["paths"]["logs"])
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"book_stage_run.{run_id}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    file_handler = logging.FileHandler(log_dir / f"book_stage_{run_id}.jsonl", mode="x", encoding="utf-8")
    stream_handler = logging.StreamHandler()
    for handler in (file_handler, stream_handler):
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    def log(message: str, **fields) -> None:
        logger.info(json.dumps({"run_id": run_id, "security": security, "module": "book_stage", "time": datetime.now(timezone.utc).isoformat(), "message": message, **fields}))
    debug_dir = None
    debug_paths = []
    if debug or config["debug"]["enabled"]:
        debug_dir = _path(config["paths"]["debug"]) / f"book_stage_{run_id}"
        debug_dir.mkdir(parents=True, exist_ok=False)
    limit = config["debug"]["max_rows_per_export"]
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("Debug export limit must be a positive integer")
    def export(name: str, frame: pd.DataFrame) -> None:
        if debug_dir is not None:
            destination = debug_dir / f"{name}.csv"
            frame.head(limit).to_csv(destination, index=False, mode="x")
            debug_paths.append(str(destination))
    log("Processing started", settings=asdict(settings), requested_start=str(start), requested_end=str(end))
    try:
        path = _path(config["paths"]["books"])
        before = path.stat()
        # Read available preceding history even when only later output is requested.
        reader = CsvDataReader(path, _path(config["paths"]["deals"]))
        books = reader.read_books(security, end=str(end) if end is not None else None)
        log("Books loaded", input_rows=len(books), missing_source_categories=books.attrs["reader"].get("missing_source_categories"))
        result = calculate_book_stage(books, settings, export if debug_dir is not None else None)
        calculation_rows = len(result)
        if lower is not None:
            result = result.loc[result["created_at"].ge(lower)].copy()
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False, mode="x")
        after = path.stat()
        unchanged = (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
        if not unchanged:
            raise RuntimeError("Raw Books changed during processing")
        summary = {"run_id": run_id, "security": security, "input_rows": len(books), "input_path": str(path), "input_min_timestamp": str(books["created_at"].min()), "input_max_timestamp": str(books["created_at"].max()), "input_dates": sorted(books["created_at"].dt.strftime("%Y-%m-%d").unique().tolist()), "input_source_bytes": before.st_size, "input_source_mtime_ns": before.st_mtime_ns, "config_sha256": config_hash, "math_sha256": math_hash, "eligible_calculation_rows": calculation_rows, "output_rows": len(result), "output_path": str(output), "debug_paths": debug_paths, "duration_seconds": perf_counter() - started, "source_metadata_unchanged": unchanged, "requested_start": str(start), "requested_end": str(end), "settings": asdict(settings), "statistics": result.attrs["book_stage"], "validation_status": "NOT_RUN", "full_history_status": "BLOCKED", "coverage_reason": "Only configured raw Book history was processed, not the full reference year"}
        manifest_path = output.parent / f"book_stage_{run_id}_summary.json"
        with manifest_path.open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2)
            stream.write("\n")
        summary["manifest_path"] = str(manifest_path)
        log("Processing completed", input_rows=len(books), output_rows=len(result), output_path=str(output), duration_seconds=summary["duration_seconds"], validation_status="NOT_RUN", full_history_status="BLOCKED")
        return summary
    except Exception as exc:
        log("Processing failed", error=f"{type(exc).__name__}: {exc}", duration_seconds=perf_counter() - started)
        raise
    finally:
        for handler in (file_handler, stream_handler):
            logger.removeHandler(handler)
            handler.close()

"""Configuration and file adapter for historical minute features."""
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

from production.data_reader import CsvDataReader, normalize_security
from production.minute_features import MinuteSettings, calculate_minute_features

ROOT = Path(__file__).resolve().parents[2]


def _path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def settings_from_config(config: dict) -> MinuteSettings:
    session = config["trading_session"]
    names = ("rule_change_date", "before_weekdays", "before_start", "before_end", "after_weekdays", "after_start", "after_end", "friday_start", "friday_end")
    values = {name: tuple(session[name]) if name.endswith("weekdays") else str(session[name]) for name in names}
    return MinuteSettings(**values, **config["minute"])


def _date_bound(value: str | None) -> str | None:
    if value is None:
        return None
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is not None:
        raise ValueError("Minute date bounds must be valid timezone-naive dates")
    return timestamp.strftime("%Y-%m-%d")


def run_minute_features(config_path: Path, *, security: str | None = None, start: str | None = None, end: str | None = None, output: Path | None = None, debug: bool = False) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    settings = settings_from_config(config)
    if config["reader"] != {"duplicate_policy": "error", "invalid_required_value_policy": "error", "category_missing_policy": "preserve_and_warn", "timestamp_column": "created_at"}:
        raise ValueError("The configured reader policies are not supported")
    security = normalize_security(security or config["security"])
    start = _date_bound(start if start is not None else config["processing"]["start"])
    end = _date_bound(end if end is not None else config["processing"]["end"])
    if start is not None and end is not None and start > end:
        raise ValueError("Processing start is after end")
    limit = config["debug"]["max_rows_per_export"]
    if type(limit) is not int or limit < 1:
        raise ValueError("Debug export limit must be a positive integer")
    run_id, started = uuid4().hex, perf_counter()
    output = output or _path(config["paths"]["output"]) / "minute" / run_id / f"minute_features{security}.csv"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite minute output: {output}")
    debug_paths = []
    debug_dir = None
    if debug or config["debug"]["enabled"]:
        debug_dir = _path(config["paths"]["debug"]) / f"minute_features_{run_id}"
        debug_dir.mkdir(parents=True, exist_ok=False)
    log_dir = _path(config["paths"]["logs"])
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"minute_features_run.{run_id}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handlers = (logging.FileHandler(log_dir / f"minute_features_{run_id}.jsonl", mode="x", encoding="utf-8"), logging.StreamHandler())
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    def log(message: str, **fields) -> None:
        logger.info(json.dumps({"run_id": run_id, "security": security, "module": "minute_features", "time": datetime.now(timezone.utc).isoformat(), "message": message, **fields}))
    def export(name: str, frame: pd.DataFrame) -> None:
        if debug_dir is not None:
            destination = debug_dir / f"{name}.csv"
            frame.head(limit).to_csv(destination, index=False, mode="x")
            debug_paths.append(str(destination))
    log("Processing started", settings=asdict(settings), start=start, end=end)
    try:
        path = _path(config["paths"]["deals"])
        before = path.stat()
        deals = CsvDataReader(_path(config["paths"]["books"]), path).read_deals(security, start=start, end=end)
        result = calculate_minute_features(deals, settings, export if debug_dir is not None else None)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, mode="x")
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError("Raw Deals changed during processing")
        summary = {
            "run_id": run_id, "security": security, "input_rows": len(deals), "output_rows": len(result),
            "input_path": str(path), "output_path": str(output), "debug_paths": debug_paths,
            "reference_path": str(_path(config["paths"]["reference_minute"])),
            "requested_start": start, "requested_end": end, "settings": asdict(settings),
            "input_min_timestamp": str(deals["created_at"].min()), "input_max_timestamp": str(deals["created_at"].max()),
            "output_min_timestamp": str(result.index.min()), "output_max_timestamp": str(result.index.max()),
            "input_source_bytes": before.st_size, "input_source_mtime_ns": before.st_mtime_ns,
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "math_sha256": hashlib.sha256((ROOT / "production/minute_features.py").read_bytes()).hexdigest(),
            "statistics": result.attrs["minute_features"], "source_metadata_unchanged": True,
            "duration_seconds": perf_counter() - started, "validation_status": "NOT_RUN",
            "scope": "Selected complete dates, z-score fitted on all resulting minutes",
            "live_ready": False,
        }
        manifest = output.parent / f"minute_features_{run_id}_summary.json"
        with manifest.open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2)
            stream.write("\n")
        summary["manifest_path"] = str(manifest)
        log("Processing completed", output_rows=len(result), output_path=str(output), duration_seconds=summary["duration_seconds"], validation_status="NOT_RUN")
        return summary
    except Exception as exc:
        log("Processing failed", error=f"{type(exc).__name__}: {exc}", duration_seconds=perf_counter() - started)
        raise
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()

"""Offline-only artifact/configuration adapter for historical research targets."""
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import pandas as pd
import yaml

from production.generate_y import generate_offline_y
from production.trend_windows import LabelSettings
from tests.reference_tools.run_minute_features import ROOT, _path, _date_bound
from tests.reference_tools.run_stage_matcher import file_sha256


def label_math_hashes() -> dict:
    return {name: file_sha256(ROOT / f"production/{name}.py") for name in ("generate_y", "trend_windows", "label_tail")}


def read_minute_artifact(path: Path) -> pd.DataFrame:
    result = pd.read_csv(path, dtype={"security_key": "string", "stage": "string"}, float_precision="round_trip")
    result["created_at"] = pd.to_datetime(result["created_at"], format="ISO8601")
    if "stage" in result:
        result["stage"] = result["stage"].fillna("")
    return result.set_index("created_at")


def run_generate_y(config_path: Path, *, input_manifest: Path, security: str | None = None, start: str | None = None, end: str | None = None, output: Path | None = None, debug: bool = False) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    source = json.loads(input_manifest.read_text(encoding="utf-8"))
    from production.data_reader import normalize_security
    security = normalize_security(security or config["security"])
    if source["security"] != security:
        raise ValueError("Offline input security differs from the requested security")
    upstream_module = "stage_matcher" if "stage_source" in source else "minute_features"
    if file_sha256(ROOT / f"production/{upstream_module}.py") != source["math_sha256"]:
        raise ValueError("Upstream mathematics changed since artifact generation")
    path = Path(source["output_path"])
    input_hash = file_sha256(path)
    if "output_sha256" in source and input_hash != source["output_sha256"]:
        raise ValueError("Offline input artifact changed since generation")
    settings = LabelSettings(**config["offline_y"])
    start, end = _date_bound(start), _date_bound(end)
    if start is not None and end is not None and start > end:
        raise ValueError("Offline start is after end")
    limit = config["debug"]["max_rows_per_export"]
    if type(limit) is not int or limit < 1:
        raise ValueError("Debug limit must be a positive integer")
    run_id, started = uuid4().hex, perf_counter()
    output = output or _path(config["paths"]["output"]) / "minute" / run_id / f"minute_full_with_y{security}.csv"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite offline label output: {output}")
    log_dir = _path(config["paths"]["logs"])
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"generate_y.{run_id}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handlers = [logging.FileHandler(log_dir / f"generate_y_{run_id}.jsonl", mode="x", encoding="utf-8"), logging.StreamHandler()]
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    def log(message: str, **values) -> None:
        logger.info(json.dumps({"run_id": run_id, "security": security, "module": "generate_y", "offline_only": True, "time": datetime.now(timezone.utc).isoformat(), "message": message, **values}, default=str))
    debug_dir = _path(config["paths"]["debug"]) / f"generate_y_{run_id}" if debug or config["debug"]["enabled"] else None
    buffers, buffered = {}, {}
    def export(name: str, frame: pd.DataFrame) -> None:
        remaining = limit - buffered.get(name, 0)
        if debug_dir is not None and remaining > 0 and not frame.empty:
            sample = frame.head(remaining).copy()
            sample.insert(0, "security_key", security)
            buffers.setdefault(name, []).append(sample)
            buffered[name] = buffered.get(name, 0) + len(sample)
    stat = path.stat()
    log("Processing started", input_path=str(path), settings=asdict(settings), start=start, end=end)
    try:
        minutes = read_minute_artifact(path)
        if len(minutes) != source["output_rows"]:
            raise ValueError("Input row count differs from its manifest")
        if start is not None:
            minutes = minutes.loc[minutes.index.normalize() >= pd.Timestamp(start)]
        if end is not None:
            minutes = minutes.loc[minutes.index.normalize() <= pd.Timestamp(end)]
        result, windows, daily = generate_offline_y(minutes, settings, export if debug_dir is not None else None, lambda values: log("Date completed", **values))
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, mode="x")
        windows_path = output.parent / f"generate_y_{run_id}_windows.csv"
        summary_path = output.parent / f"generate_y_{run_id}_dates.csv"
        windows.to_csv(windows_path, index=False, mode="x")
        daily.to_csv(summary_path, index=False, mode="x")
        debug_paths = []
        if debug_dir is not None:
            debug_dir.mkdir(parents=True, exist_ok=False)
            for name, parts in buffers.items():
                destination = debug_dir / f"{name}.csv"
                pd.concat(parts, ignore_index=True).to_csv(destination, index=False, mode="x")
                debug_paths.append(str(destination))
        if (path.stat().st_size, path.stat().st_mtime_ns) != (stat.st_size, stat.st_mtime_ns) or file_sha256(path) != input_hash:
            raise RuntimeError("Offline input changed during processing")
        summary = {"run_id": run_id, "security": security, "offline_only": True, "live_ready": False, "input_path": str(path), "input_manifest": str(input_manifest.resolve()), "input_rows": len(minutes), "output_rows": len(result), "output_path": str(output), "windows_path": str(windows_path), "daily_summary_path": str(summary_path), "debug_paths": debug_paths, "input_sha256": input_hash, "output_sha256": file_sha256(output), "math_hashes": label_math_hashes(), "config_sha256": file_sha256(config_path), "settings": asdict(settings), "stage_source": source.get("stage_source", "NO_STAGE_INPUT"), "requested_start": start, "requested_end": end, "reference_path": str(_path(config["paths"]["reference_minute"])), "statistics": result.attrs["offline_y"], "label_counts": {str(key): int(value) for key, value in result["Y"].value_counts().items()}, "validation_status": "NOT_RUN", "duration_seconds": perf_counter() - started, "source_metadata_unchanged": True}
        manifest_path = output.parent / f"generate_y_{run_id}_summary.json"
        with manifest_path.open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2)
            stream.write("\n")
        summary["manifest_path"] = str(manifest_path)
        log("Processing completed", output_rows=len(result), output_path=str(output), duration_seconds=summary["duration_seconds"], validation_status="NOT_RUN")
        return summary
    except Exception as exc:
        log("Processing failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()

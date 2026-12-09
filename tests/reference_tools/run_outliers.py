"""Historical event artifact adapter with explicit fixture and generated provenance."""
from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import pandas as pd
import yaml

from production.data_reader import normalize_security
from production.outliers import OutlierSettings, detect_outliers
from production.event_features import aggregate_event_areas, enrich_event_prices, event_availability_audit
from tests.reference_tools.run_minute_features import ROOT, _path, _date_bound
from tests.reference_tools.run_stage_matcher import file_sha256


def event_math_hashes() -> dict:
    return {name: file_sha256(ROOT / f"production/{name}.py") for name in ("outliers", "event_features")}


def read_event_input(path: Path, security: str, *, reference: bool = False) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"security_key": "string", "stage": "string", "target_date": "string"}, float_precision="round_trip")
    column = "time" if reference else "created_at"
    frame[column] = pd.to_datetime(frame[column], format="%d/%m/%Y %H:%M" if reference else "ISO8601")
    if "target_date" in frame:
        frame["target_date"] = pd.to_datetime(frame["target_date"], format="%d/%m/%Y" if reference else "%Y-%m-%d")
    if "security_key" not in frame:
        if not reference:
            raise ValueError("Generated event input must contain security_key")
        frame["security_key"] = security
    if not frame["security_key"].eq(security).all():
        raise ValueError("Unexpected security in event input")
    if "stage" in frame:
        frame["stage"] = frame["stage"].fillna("")
    return frame.rename(columns={column: "created_at"}).set_index("created_at")


def run_outliers(config_path: Path, *, input_manifest: Path | None = None, reference_minute: Path | None = None, security: str | None = None, start: str | None = None, end: str | None = None, output: Path | None = None, debug: bool = False) -> dict:
    if (input_manifest is None) == (reference_minute is None):
        raise ValueError("Provide exactly one input manifest or explicitly labelled reference-minute fixture")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    security = normalize_security(security or config["security"])
    values = dict(config["outliers"])
    values["movement_quantiles"] = tuple(values["movement_quantiles"])
    settings = OutlierSettings(**values)
    upstream = None
    if input_manifest is not None:
        upstream = json.loads(input_manifest.read_text(encoding="utf-8"))
        if upstream["security"] != security:
            raise ValueError("Input manifest security differs from requested security")
        if "math_hashes" in upstream:
            hashes = upstream["math_hashes"]
            if set(hashes) != {"generate_y", "trend_windows", "label_tail"}:
                raise ValueError("Unsupported event input manifest type")
        else:
            name = "stage_matcher" if "stage_source" in upstream else "minute_features"
            hashes = {name: upstream["math_sha256"]}
        if any(file_sha256(ROOT / f"production/{name}.py") != digest for name, digest in hashes.items()):
            raise ValueError("Upstream mathematics changed since artifact generation")
        path = Path(upstream["output_path"])
    else:
        path = reference_minute
    digest = file_sha256(path)
    if upstream is not None and "output_sha256" in upstream and digest != upstream["output_sha256"]:
        raise ValueError("Upstream event input changed since generation")
    start, end = _date_bound(start), _date_bound(end)
    if start is not None and end is not None and start > end:
        raise ValueError("Event start is after end")
    run_id, started = uuid4().hex, perf_counter()
    output = output or _path(config["paths"]["output"]) / "outliers" / run_id / f"outliers{security}.csv"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite event output: {output}")
    limit = config["debug"]["max_rows_per_export"]
    if type(limit) is not int or limit < 1:
        raise ValueError("Debug row limit must be a positive integer")
    debug_dir = _path(config["paths"]["debug"]) / f"outliers_{run_id}" if debug or config["debug"]["enabled"] else None
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=False)
    debug_paths = []
    def export(name: str, frame: pd.DataFrame) -> None:
        if debug_dir is not None:
            destination = debug_dir / f"{name}.csv"
            frame.head(limit).to_csv(destination, index=False, mode="x")
            debug_paths.append(str(destination))
    log_dir = _path(config["paths"]["logs"])
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"outliers.{run_id}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handlers = [logging.FileHandler(log_dir / f"outliers_{run_id}.jsonl", mode="x", encoding="utf-8"), logging.StreamHandler()]
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    def log(message: str, **fields) -> None:
        logger.info(json.dumps({"run_id": run_id, "security": security, "module": "outliers", "time": datetime.now(timezone.utc).isoformat(), "message": message, **fields}, default=str))
    stat = path.stat()
    log("Processing started", input_path=str(path), input_kind="reference_fixture" if reference_minute is not None else "generated", settings=asdict(settings))
    try:
        minutes = read_event_input(path, security, reference=reference_minute is not None)
        if upstream is not None and len(minutes) != upstream["output_rows"]:
            raise ValueError("Event input row count differs from its manifest")
        if start is not None:
            minutes = minutes.loc[minutes.index.normalize() >= pd.Timestamp(start)]
        if end is not None:
            minutes = minutes.loc[minutes.index.normalize() <= pd.Timestamp(end)]
        rows, candidates, coverage = detect_outliers(minutes, settings, export if debug_dir is not None else None)
        areas = aggregate_event_areas(rows)
        defaulted = areas.attrs.get("defaulted_stage_columns", [])
        events = enrich_event_prices(areas, rows, settings)
        availability = event_availability_audit(events, settings)
        export("aggregated_events", events)
        output.parent.mkdir(parents=True, exist_ok=True)
        events.to_csv(output, index=False, mode="x")
        artifacts = {}
        for name, frame in (("minute_rows", rows), ("candidates", candidates), ("coverage", coverage), ("availability", availability)):
            destination = output.parent / f"outliers_{run_id}_{name}.csv"
            frame.to_csv(destination, index=False, mode="x")
            artifacts[name] = str(destination)
        if (path.stat().st_size, path.stat().st_mtime_ns) != (stat.st_size, stat.st_mtime_ns) or file_sha256(path) != digest:
            raise RuntimeError("Event input changed during processing")
        summary = {"run_id": run_id, "security": security, "input_path": str(path.resolve()), "input_manifest": str(input_manifest.resolve()) if input_manifest else None, "input_kind": "reference_fixture" if reference_minute is not None else "generated", "stage_source": upstream.get("stage_source", "NO_STAGE_INPUT") if upstream else "reference", "has_offline_y": "Y" in minutes, "live_ready": False, "input_rows": len(minutes), "retained_rows": len(rows), "retained_dates": int(rows["target_date"].nunique()), "output_rows": len(events), "output_path": str(output), "artifacts": artifacts, "debug_paths": debug_paths, "defaulted_stage_columns": defaulted, "input_min_time": str(minutes.index.min()), "input_max_time": str(minutes.index.max()), "settings": asdict(settings), "requested_start": start, "requested_end": end, "reference_path": str(_path(config["paths"]["reference_outliers"])), "input_sha256": digest, "output_sha256": file_sha256(output), "math_hashes": event_math_hashes(), "config_sha256": file_sha256(config_path), "volume_candidates": len(candidates), "confirmed_candidates": int(candidates["confirmed"].sum()), "fully_overwritten_candidates": int(candidates["fully_overwritten"].sum()), "source_metadata_unchanged": True, "validation_status": "NOT_RUN", "duration_seconds": perf_counter() - started}
        destination = output.parent / f"outliers_{run_id}_summary.json"
        with destination.open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2)
            stream.write("\n")
        summary["manifest_path"] = str(destination)
        log("Processing completed", input_rows=len(minutes), retained_rows=len(rows), output_rows=len(events), duration_seconds=summary["duration_seconds"], output_path=str(output), validation_status="NOT_RUN", defaulted_stage_columns=defaulted)
        return summary
    except Exception as exc:
        log("Processing failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()

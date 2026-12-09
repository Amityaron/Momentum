"""Explicit artifact I/O for historical Stage matching, without Y generation."""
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
from production.minute_features import filter_trading_hours
from production.stage_matcher import MatcherSettings, calculate_stage_features, join_stage_features
from tests.reference_tools.run_minute_features import ROOT, _path, _date_bound, settings_from_config


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_stage_artifact(path: Path) -> pd.DataFrame:
    columns = ["id", "security_number", "created_at", "total_volume", "stage", "stage_ready"]
    frame = pd.read_csv(path, usecols=columns, dtype={"id": "string", "security_number": "string", "stage": "string", "stage_ready": "string"}, float_precision="round_trip", keep_default_na=False)
    frame["created_at"] = pd.to_datetime(frame["created_at"], format="mixed", errors="raise")
    if not frame["stage_ready"].isin(["True", "False"]).all():
        raise ValueError("Stage artifact readiness must contain True or False")
    frame["stage_ready"] = frame["stage_ready"].eq("True")
    frame["source_id_key"] = frame["id"]
    # IDs are validated again in the pure matcher, without floating-point casts.
    if not frame["id"].str.fullmatch(r"[1-9]\d*").all():
        raise ValueError("Stage artifact source IDs must be positive integer strings")
    security_map = {value: normalize_security(value) for value in frame["security_number"].unique()}
    frame["security_key"] = frame["security_number"].map(security_map)
    return frame


def run_stage_matcher(config_path: Path, *, minute_manifest: Path, stage_book: Path, stage_source: str, stage_manifest: Path | None = None, security: str | None = None, start: str | None = None, end: str | None = None, output: Path | None = None, debug: bool = False) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config["reader"] != {"duplicate_policy": "error", "invalid_required_value_policy": "error", "category_missing_policy": "preserve_and_warn", "timestamp_column": "created_at"}:
        raise ValueError("Configured reader policies are not supported")
    minute_run = json.loads(minute_manifest.read_text(encoding="utf-8"))
    security = normalize_security(security or config["security"])
    if minute_run["security"] != security:
        raise ValueError("Minute artifact security differs from requested security")
    if minute_run["math_sha256"] != hashlib.sha256((ROOT / "production/minute_features.py").read_bytes()).hexdigest():
        raise ValueError("Minute mathematics changed since the artifact was generated")
    if minute_run["settings"] != json.loads(json.dumps(asdict(settings_from_config(config)))):
        raise ValueError("Session/minute settings differ from the minute artifact")
    policy = config["stage"]
    settings = MatcherSettings(policy["match_by_security_legacy"], policy["filter_ready_legacy"], policy["look_forward_last_deal_legacy"])
    if stage_source not in ("computed", "reference"):
        raise ValueError("Stage source must be explicitly computed or reference")
    stage_run = None
    if stage_source == "computed":
        if stage_manifest is None:
            raise ValueError("Computed Stage input requires its calculation manifest")
        stage_run = json.loads(stage_manifest.read_text(encoding="utf-8"))
        if Path(stage_run["output_path"]).resolve() != stage_book.resolve() or stage_run["security"] != security:
            raise ValueError("Stage manifest does not describe the requested artifact/security")
        if stage_run["math_sha256"] != hashlib.sha256((ROOT / "production/book_stage.py").read_bytes()).hexdigest():
            raise ValueError("Book Stage mathematics changed since artifact generation")
    elif stage_manifest is not None:
        raise ValueError("Reference input must not claim a computed Stage manifest")
    if stage_book.resolve() == _path(config["paths"]["reference_stage"]).resolve() and stage_source != "reference":
        raise ValueError("The historical Stage reference must be labelled reference")
    start, end = _date_bound(start), _date_bound(end)
    if start is not None and end is not None and start > end:
        raise ValueError("Processing start is after end")
    limit = config["debug"]["max_rows_per_export"]
    if type(limit) is not int or limit < 1:
        raise ValueError("Debug limit must be a positive integer")
    run_id, started = uuid4().hex, perf_counter()
    output = output or _path(config["paths"]["output"]) / "minute" / run_id / f"minute_with_stage{security}.csv"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite Stage minute output: {output}")
    debug_dir = _path(config["paths"]["debug"]) / f"stage_matcher_{run_id}" if debug or config["debug"]["enabled"] else None
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=False)
    log_dir = _path(config["paths"]["logs"])
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"stage_matcher.{run_id}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handlers = [logging.FileHandler(log_dir / f"stage_matcher_{run_id}.jsonl", mode="x", encoding="utf-8"), logging.StreamHandler()]
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    def log(message: str, **values) -> None:
        logger.info(json.dumps({"run_id": run_id, "security": security, "module": "stage_matcher", "time": datetime.now(timezone.utc).isoformat(), "message": message, **values}))
    debug_paths = []
    def export(name: str, frame: pd.DataFrame) -> None:
        if debug_dir is not None:
            path = debug_dir / f"{name}.csv"
            frame.head(limit).to_csv(path, index=False, mode="x")
            debug_paths.append(str(path))
    source_path = Path(minute_run["input_path"])
    minute_path = Path(minute_run["output_path"])
    inputs = [source_path, minute_path, stage_book]
    before = {str(path): (path.stat().st_size, path.stat().st_mtime_ns) for path in inputs}
    log("Processing started", stage_source=stage_source, start=start, end=end)
    try:
        if before[str(source_path)] != (minute_run["input_source_bytes"], minute_run["input_source_mtime_ns"]):
            raise ValueError("Deals metadata changed since minute generation")
        deals = CsvDataReader(_path(config["paths"]["books"]), source_path).read_deals(security, start=minute_run["requested_start"], end=minute_run["requested_end"])
        # Keep the exact full minute-input sort scope, then select output dates.
        deals = deals.loc[deals["jumbo"].eq(0)].sort_values("created_at").reset_index(drop=True)
        deals = filter_trading_hours(deals, settings_from_config(config))
        minutes = pd.read_csv(minute_path, dtype={"security_key": "string"}, float_precision="round_trip")
        minutes["created_at"] = pd.to_datetime(minutes["created_at"], format="ISO8601")
        if not minutes["security_key"].eq(security).all():
            raise ValueError("Minute CSV contains unexpected securities")
        for bound, operation in ((start, "ge"), (end, "le")):
            if bound is not None:
                deals = deals.loc[getattr(deals["created_at"].dt.normalize(), operation)(pd.Timestamp(bound))]
                minutes = minutes.loc[getattr(minutes["created_at"].dt.normalize(), operation)(pd.Timestamp(bound))]
        books = load_stage_artifact(stage_book)
        if stage_run is not None and len(books) != stage_run["output_rows"]:
            raise ValueError("Computed Stage artifact row count differs from its manifest")
        stages, audit = calculate_stage_features(deals, books, settings, export if debug_dir is not None else None)
        joined = join_stage_features(minutes.set_index("created_at"), stages)
        output.parent.mkdir(parents=True, exist_ok=True)
        joined.to_csv(output, mode="x")
        audit_path = output.parent / f"stage_matcher_{run_id}_audit.csv"
        audit.to_csv(audit_path, index=False, mode="x")
        for path in inputs:
            if before[str(path)] != (path.stat().st_size, path.stat().st_mtime_ns):
                raise RuntimeError(f"Input changed during Stage matching: {path}")
        summary = {"run_id": run_id, "security": security, "input_rows": len(deals), "output_rows": len(joined), "stage_source": stage_source, "stage_book_path": str(stage_book.resolve()), "stage_manifest": str(stage_manifest) if stage_manifest else None, "minute_manifest": str(minute_manifest.resolve()), "minute_path": str(minute_path), "input_path": str(source_path), "output_path": str(output), "audit_path": str(audit_path), "debug_paths": debug_paths, "reference_minute_path": str(_path(config["paths"]["reference_minute"])), "requested_start": start, "requested_end": end, "statistics": stages.attrs["stage_matcher"], "input_metadata": before, "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(), "math_sha256": hashlib.sha256((ROOT / "production/stage_matcher.py").read_bytes()).hexdigest(), "stage_artifact_sha256": file_sha256(stage_book), "output_sha256": file_sha256(output), "source_metadata_unchanged": True, "validation_status": "NOT_RUN", "live_ready": False, "duration_seconds": perf_counter() - started}
        destination = output.parent / f"stage_matcher_{run_id}_summary.json"
        with destination.open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2)
            stream.write("\n")
        summary["manifest_path"] = str(destination)
        log("Processing completed", input_rows=len(deals), output_rows=len(joined), duration_seconds=summary["duration_seconds"], output_path=str(output), validation_status="NOT_RUN")
        return summary
    except Exception as exc:
        log("Processing failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()

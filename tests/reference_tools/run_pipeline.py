"""Historical pipeline adapter with explicit scope, immutable artifacts and logs."""
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import pandas as pd
import yaml

from production.data_reader import normalize_security
from tests.reference_engine.pipeline import PipelineFailure, execute_pipeline, pipeline_plan
from tests.reference_tools.pipeline_inputs import fingerprint, inspect_inputs, load_upstream, verify_fingerprints
from tests.reference_tools.run_book_stage import run_book_stage, settings_from_config as book_settings
from tests.reference_tools.run_minute_features import ROOT, _date_bound, _path, run_minute_features, settings_from_config as minute_settings
from tests.reference_tools.run_stage_matcher import file_sha256, run_stage_matcher


def write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, default=str)
        stream.write("\n")


def stage_adapter(name: str):
    # Offline target code is loaded only for an explicitly requested offline step.
    if name == "generate-y":
        from tests.reference_tools.run_generate_y import run_generate_y
        return run_generate_y
    if name == "outliers":
        from tests.reference_tools.run_outliers import run_outliers
        return run_outliers
    return {"book-stage": run_book_stage, "minute-features": run_minute_features, "stage-matcher": run_stage_matcher}[name]


def verify_artifact(result: dict, security: str) -> dict:
    if result["security"] != security or result["output_rows"] < 0:
        raise ValueError("Stage returned an invalid security or row count")
    path = Path(result["output_path"])
    digest = file_sha256(path)
    if "output_sha256" in result and digest != result["output_sha256"]:
        raise ValueError("Stage output differs from its recorded hash")
    if not Path(result["manifest_path"]).is_file():
        raise ValueError("Stage did not write its manifest")
    stored = json.loads(Path(result["manifest_path"]).read_text(encoding="utf-8"))
    for key in ("security", "output_rows", "output_path", "run_id"):
        if stored[key] != result[key]:
            raise ValueError(f"Stage manifest and returned artifact disagree: {key}")
    return {**result, "pipeline_output_sha256": digest}


def select_scope(coverage: pd.DataFrame, allow_partial: bool) -> dict:
    requested = coverage.loc[coverage["requested"]]
    selected = coverage.loc[coverage["selected"]]
    missing = requested.loc[~requested["book_date_available"]]
    warmup = selected.loc[selected["incomplete_book_warmup"]]
    if requested.empty or selected.empty:
        raise ValueError("No requested trading dates have Book coverage")
    if (len(missing) or len(warmup)) and not allow_partial:
        raise ValueError(f"Incomplete Book coverage: {len(missing)} missing dates and {len(warmup)} warmup dates. Use --allow-partial only for an explicit subset run")
    lower, upper = selected["target_date"].min(), selected["target_date"].max()
    if missing["target_date"].between(lower, upper).any():
        raise ValueError("Book coverage has internal date gaps. Select a contiguous covered date range")
    return {"start": lower.strftime("%Y-%m-%d"), "end": upper.strftime("%Y-%m-%d"), "requested_dates": len(requested), "selected_dates": len(selected), "missing_book_dates": missing["target_date"].dt.strftime("%Y-%m-%d").tolist(), "warmup_dates": warmup["target_date"].dt.strftime("%Y-%m-%d").tolist(), "coverage_status": "PARTIAL" if len(missing) or len(warmup) else "REQUESTED_DATES_COVERED", "coverage_basis": "Observed eligible dates, not verified source arrival or intraday completeness"}


def check_reuse(config: dict, security: str, minute_manifest: Path | None, stage_manifest: Path | None, stage_source: str) -> dict:
    reused = {}
    if minute_manifest is not None:
        run = load_upstream(minute_manifest, "minute_features", security)
        if run["settings"] != json.loads(json.dumps(asdict(minute_settings(config)))):
            raise ValueError("Reused minute settings differ from pipeline configuration")
        reused["minute-features"] = run
    if stage_manifest is not None:
        if stage_source != "computed":
            raise ValueError("A reference Stage source cannot use a computed Stage manifest")
        run = load_upstream(stage_manifest, "book_stage", security)
        if run["settings"] != json.loads(json.dumps(asdict(book_settings(config)))):
            raise ValueError("Reused Book settings differ from pipeline configuration")
        source = Path(run["input_path"])
        stat = source.stat()
        if source.resolve() != _path(config["paths"]["books"]).resolve() or (stat.st_size, stat.st_mtime_ns) != (run["input_source_bytes"], run["input_source_mtime_ns"]):
            raise ValueError("Reused Book Stage does not describe unchanged configured Books")
        reused["book-stage"] = run
    return reused


def build_runner(config_path: Path, run_dir: Path, security: str, stage_source: str, stage_book: Path | None, scope: dict, reused: dict, offline_y: bool, debug: bool, allow_partial: bool):
    def run_step(name: str, results: dict) -> dict:
        if name in reused:
            return {**verify_artifact(reused[name], security), "reused": True}
        output_names = {"book-stage": f"df_Stage_Book{security}.csv", "minute-features": f"minute_features{security}.csv", "stage-matcher": f"minute_with_stage{security}.csv", "generate-y": f"minute_full_with_y{security}.csv", "outliers": f"outliers{security}.csv"}
        kwargs = {"security": security, "output": run_dir / "artifacts" / name / output_names[name], "debug": debug}
        if name == "stage-matcher":
            book_run = results.get("book-stage")
            kwargs.update(minute_manifest=Path(results["minute-features"]["manifest_path"]), stage_book=Path(book_run["output_path"]) if book_run else stage_book, stage_source=stage_source, stage_manifest=Path(book_run["manifest_path"]) if book_run else None, start=scope["start"], end=scope["end"])
        elif name in {"generate-y", "outliers"}:
            dependency = "generate-y" if name == "outliers" and offline_y else "stage-matcher"
            kwargs["input_manifest"] = Path(results[dependency]["manifest_path"])
        result = verify_artifact(stage_adapter(name)(config_path, **kwargs), security)
        if name == "stage-matcher" and not allow_partial and result["statistics"]["minutes_selecting_unready_books"]:
            raise ValueError("Selected minutes use unready Books, strict coverage cannot pass")
        return {**result, "reused": False}
    return run_step


def run_pipeline(config_path: Path, *, security: str | None = None, start: str | None = None, end: str | None = None, output: Path | None = None, stage_source: str = "computed", stage_book: Path | None = None, minute_manifest: Path | None = None, stage_manifest: Path | None = None, offline_y: bool = False, allow_partial: bool = False, debug: bool = False, upload_outliers: bool = False, db_config: Path | None = None) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    security = normalize_security(security or config["security"])
    plan = pipeline_plan(stage_source, offline_y)
    if type(allow_partial) is not bool:
        raise ValueError("allow_partial must be a boolean")
    if type(upload_outliers) is not bool:
        raise ValueError("upload_outliers must be a boolean")
    if upload_outliers:
        from production.mysql_connection import load_mysql_settings
        db_config = _path(str(db_config or ROOT / "config/mysql.yaml")).resolve()
        load_mysql_settings(db_config)
    start = _date_bound(start if start is not None else config["processing"]["start"])
    end = _date_bound(end if end is not None else config["processing"]["end"])
    if start and end and start > end:
        raise ValueError("Pipeline start is after end")
    if stage_source == "computed" and stage_book is not None:
        raise ValueError("Computed Stage uses raw Books or --stage-manifest, not --stage-book")
    if stage_source == "reference":
        stage_book = (stage_book or _path(config["paths"]["reference_stage"])).resolve()
    reused = check_reuse(config, security, minute_manifest, stage_manifest, stage_source)
    if "book-stage" in reused:
        stage_book = Path(reused["book-stage"]["output_path"])
    run_id, started = uuid4().hex, perf_counter()
    run_dir = (output or _path(config["paths"]["output"]) / "pipeline" / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    summary = {"run_id": run_id, "security": security, "execution_status": "STARTED", "stage_source": stage_source, "offline_y": offline_y, "allow_partial": allow_partial, "requested_start": start, "requested_end": end, "live_ready": False, "validation_status": "NOT_RUN", "config_source": str(config_path.resolve()), "config_source_sha256": file_sha256(config_path), "math_sha256": file_sha256(ROOT / "tests/reference_engine/pipeline.py"), "steps": [], "output_directory": str(run_dir), "full_year_raw_book_reconstruction": "BLOCKED_MISSING_HISTORY"}
    summary["sql_upload"] = {"requested": upload_outliers, "status": "PENDING" if upload_outliers else "NOT_REQUESTED"}
    log_path = run_dir / "pipeline.jsonl"
    def log(message: str, **values) -> None:
        if "run_id" in values:
            values["stage_run_id"] = values.pop("run_id")
        record = {"run_id": run_id, "security": security, "module": "pipeline", "time": datetime.now(timezone.utc).isoformat(), "message": message, **values}
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, default=str) + "\n")
        print(json.dumps(record, default=str), flush=True)
    tracked = []
    try:
        log("Processing started", stage_source=stage_source, offline_y=offline_y, allow_partial=allow_partial)
        tracked = [fingerprint(config_path, content=True)]
        if upload_outliers:
            tracked.append(fingerprint(db_config, content=True))
        code_paths = list((ROOT / "production").glob("*.py"))
        code_paths.extend(ROOT / f"tests/reference_tools/{name}.py" for name in ("run_pipeline", "pipeline_inputs", "run_book_stage", "run_minute_features", "run_stage_matcher", "run_generate_y", "run_outliers"))
        if upload_outliers:
            code_paths.append(ROOT / "tests/reference_tools/run_upload_outliers.py")
        summary["code_fingerprints"] = [fingerprint(path, content=True) for path in code_paths]
        tracked.extend(fingerprint(_path(config["paths"][key])) for key in ("books", "deals"))
        for run in reused.values():
            tracked.extend([fingerprint(Path(run["manifest_path"]), content=True), fingerprint(Path(run["output_path"]), content=True)])
        if stage_source == "reference":
            tracked.append(fingerprint(stage_book, content=True))
        summary["input_fingerprints"] = tracked
        coverage = inspect_inputs(config, security, stage_source=stage_source, stage_book=stage_book, start=start, end=end, minute_run=reused.get("minute-features"))
        coverage.to_csv(run_dir / "coverage.csv", index=False, mode="x")
        scope = select_scope(coverage, allow_partial)
        summary["scope"] = scope
        log("Coverage inspected", **scope)
        # Do not refit whole-input z-score on a requested Book/date subset.
        config["processing"]["start"] = None
        config["processing"]["end"] = None
        for key, directory in (("output", "artifacts"), ("debug", "debug"), ("logs", "logs"), ("reports", "reports")):
            config["paths"][key] = str(run_dir / directory)
        snapshot = run_dir / "settings.yaml"
        with snapshot.open("x", encoding="utf-8") as stream:
            yaml.safe_dump(config, stream, sort_keys=False)
        summary["effective_config_sha256"] = file_sha256(snapshot)
        runner = build_runner(snapshot, run_dir, security, stage_source, stage_book, scope, reused, offline_y, debug, allow_partial)
        results, records = execute_pipeline(plan, runner, log)
        summary["steps"] = records
        summary["stage_artifacts"] = {name: {key: value.get(key) for key in ("run_id", "manifest_path", "output_path", "output_rows", "pipeline_output_sha256", "reused", "debug_paths")} for name, value in results.items()}
        summary["output_path"] = results["outliers"]["output_path"]
        summary["output_rows"] = results["outliers"]["output_rows"]
        verify_fingerprints(tracked)
        verify_fingerprints(summary["code_fingerprints"])
        summary["inputs_unchanged"] = True
        if upload_outliers:
            artifact = results["outliers"]
            if artifact["output_rows"] == 0:
                summary["sql_upload"].update(status="SKIPPED_EMPTY", input_rows=0, inserted_rows=0)
                log("SQL upload skipped", reason="No outlier events")
            else:
                from tests.reference_tools.run_upload_outliers import run_upload_outliers
                def verify_before_commit():
                    verify_fingerprints(tracked)
                    verify_fingerprints(summary["code_fingerprints"])
                    if file_sha256(snapshot) != summary["effective_config_sha256"]:
                        raise ValueError("Pipeline configuration snapshot changed before SQL commit")
                upload_started = perf_counter()
                summary["sql_upload"]["status"] = "STARTED"
                log("SQL upload started", output_path=artifact["output_path"])
                try:
                    uploaded = run_upload_outliers(snapshot, db_config, events=Path(artifact["output_path"]), security=security, commit=True, expected_sha256=artifact["pipeline_output_sha256"], expected_rows=artifact["output_rows"], verify_before_commit=verify_before_commit)
                    summary["sql_upload"].update(uploaded)
                    summary["steps"].append({"step": "upload-outliers", "status": "COMPLETED", "manifest_path": uploaded["report_path"], "output_rows": uploaded["inserted_rows"], "duration_seconds": perf_counter() - upload_started})
                    log("SQL upload completed", inserted_rows=uploaded["inserted_rows"], identical_rows=uploaded["identical_rows"], report_path=uploaded["report_path"])
                except Exception as exc:
                    summary["sql_upload"].update(status="FAILED", error_type=type(exc).__name__)
                    summary["failed_step"] = "upload-outliers"
                    summary["steps"].append({"step": "upload-outliers", "status": "FAILED", "duration_seconds": perf_counter() - upload_started})
                    raise RuntimeError(f"SQL upload failed ({type(exc).__name__}). Generated CSV retained at {artifact['output_path']}. Run upload-outliers on that file to inspect or retry") from exc
        summary["execution_status"] = "COMPLETED"
        log("Processing completed", input_rows=results["minute-features"]["input_rows"], output_rows=summary["output_rows"], duration_seconds=perf_counter() - started, coverage_status=scope["coverage_status"], validation_status="NOT_RUN")
    except Exception as exc:
        summary["execution_status"] = "FAILED"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, PipelineFailure):
            summary["steps"] = exc.records
            summary["failed_step"] = exc.step
        log("Processing failed", error=summary["error"], duration_seconds=perf_counter() - started)
        raise
    finally:
        summary["duration_seconds"] = perf_counter() - started
        summary["artifact_inventory"] = [fingerprint(path, content=True) for path in sorted(run_dir.rglob("*")) if path.is_file()]
        summary["manifest_path"] = str(run_dir / "pipeline_summary.json")
        write_json(Path(summary["manifest_path"]), summary)
    return summary

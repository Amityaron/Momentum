"""Independent RF train/predict adapters using existing historical event artifacts."""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import yaml

from production.data_reader import normalize_security
from production.rf_dataset import KEYS, build_training_dataset, feature_matrix, prepare_events
from production.rf_evaluation import evaluate_rf
from production.rf_model import predict_rf, train_rf
from tests.reference_tools.pipeline_inputs import fingerprint, verify_fingerprints
from tests.reference_tools.rf_artifacts import export_evaluation, load_model, save_model, settings_from_dict
from tests.reference_tools.run_minute_features import ROOT, _date_bound, _path
from tests.reference_tools.run_pipeline import write_json
from tests.reference_tools.run_stage_matcher import file_sha256


def read_events(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"security_key": "string", "stage": "string"}, float_precision="round_trip")


def log_event(directory: Path, run_id: str, message: str, **values) -> None:
    record = {"run_id": run_id, "module": "rf", "time": datetime.now(timezone.utc).isoformat(), "message": message, **values}
    with (directory / "run.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


def filter_dates(frame: pd.DataFrame, start: str | None, end: str | None) -> pd.DataFrame:
    lower, upper = _date_bound(start), _date_bound(end)
    if lower and upper and lower > upper:
        raise ValueError("RF start is after end")
    dates = pd.to_datetime(frame["target_date"], format="mixed")
    if lower:
        frame = frame.loc[dates.ge(pd.Timestamp(lower))]
    if upper:
        frame = frame.loc[dates.le(pd.Timestamp(upper))]
    return frame.copy()


def rf_code_fingerprints() -> list[dict]:
    names = ["production/rf_dataset.py", "production/rf_model.py", "production/rf_evaluation.py", "tests/reference_tools/rf_artifacts.py", "tests/reference_tools/run_rf.py"]
    return [fingerprint(ROOT / name, content=True) for name in names]


def run_rf_train(config_path: Path, *, input_manifest: Path | None = None, output: Path | None = None, start: str | None = None, end: str | None = None, debug: bool = False) -> dict:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    security = normalize_security(config["security"])
    settings = settings_from_dict(config["rf"])
    limit = config["debug"]["max_rows_per_export"]
    if type(limit) is not int or limit < 1:
        raise ValueError("RF debug limit must be a positive integer")
    source_manifest = input_manifest or config.get("input_manifest")
    if not source_manifest:
        raise ValueError("Provide --input-manifest from the successful Outliers pipeline run")
    manifest_path = _path(source_manifest)
    source = json.loads(manifest_path.read_text(encoding="utf-8"))
    if source["security"] != security or "artifacts" not in source:
        raise ValueError("Training input must be an outlier artifact manifest for the configured security")
    events_path = Path(source["output_path"])
    if file_sha256(events_path) != source["output_sha256"]:
        raise ValueError("Event artifact hash differs from its manifest")
    from tests.reference_tools.run_outliers import event_math_hashes
    if source["math_hashes"] != event_math_hashes():
        raise ValueError("Event mathematics changed since artifact generation")
    minute_path = Path(source["artifacts"]["minute_rows"])
    inputs = [fingerprint(path, content=True) for path in (config_path, manifest_path, events_path, minute_path)]
    code = rf_code_fingerprints()
    run_id, started = uuid4().hex, perf_counter()
    directory = (output or _path(config["output_root"]) / security / run_id).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    summary = {"run_id": run_id, "security": security, "execution_status": "STARTED", "evaluation_scope": "IN_SAMPLE", "live_ready": False, "settings": asdict(settings), "input_fingerprints": inputs, "code_fingerprints": code, "has_holdout": False}
    try:
        log_event(directory, run_id, "Training started", security=security)
        with (directory / "settings.yaml").open("x", encoding="utf-8") as stream:
            yaml.safe_dump(config, stream, sort_keys=False)
        events = read_events(events_path)
        if len(events) != source["output_rows"]:
            raise ValueError("Event row count differs from manifest")
        events = filter_dates(events, start, end)
        minutes = read_events(minute_path)
        accepted, rejected = build_training_dataset(events, minutes, settings, security)
        log_event(directory, run_id, "Training dataset prepared", selected_events=len(events), accepted=len(accepted), rejected=len(rejected))
        model = train_rf(accepted, settings)
        predictions = predict_rf(model, accepted, settings.features)
        evaluation = evaluate_rf(accepted[settings.target], predictions["RF_prediction"])
        provenance = {"input_fingerprints": inputs, "code_fingerprints": code, "training_rows": len(accepted), "first_date": str(accepted["target_date"].min()), "last_date": str(accepted["target_date"].max()), "class_counts": {str(key): int(value) for key, value in accepted[settings.target].value_counts().items()}}
        metadata = save_model(model, settings, security, run_id, directory, provenance)
        export_evaluation(directory / "reports", evaluation)
        rejected.to_csv(directory / "reports/rejected_training_rows.csv", index=False, mode="x")
        results = pd.concat([accepted, predictions], axis=1)
        results["model_id"] = run_id
        results["evaluation_scope"] = "IN_SAMPLE"
        results.to_csv(directory / "training_predictions.csv", index=False, mode="x")
        # Persist every accepted target identity so training membership is auditable.
        accepted[[*KEYS, "event_start", settings.target] + [name for name in ("rf_target_requested_time", "rf_target_actual_time") if name in accepted]].to_csv(directory / "training_membership.csv", index=False, mode="x")
        if debug:
            debug_dir = directory / "debug"
            debug_dir.mkdir()
            accepted.head(limit).to_csv(debug_dir / "training_dataset.csv", index=False, mode="x")
            matrix = feature_matrix(accepted, settings.features)
            matrix.head(limit).to_csv(debug_dir / "features_before_imputation.csv", index=False, mode="x")
            pd.DataFrame(model.named_steps["imputer"].transform(matrix.head(limit)), columns=settings.features).to_csv(debug_dir / "features_after_imputation.csv", index=False, mode="x")
        restored, _, _ = load_model(directory / "model.joblib")
        pd.testing.assert_frame_equal(predictions, predict_rf(restored, accepted, settings.features), check_exact=True)
        verify_fingerprints(inputs + code)
        summary.update(execution_status="COMPLETED", training_rows=len(accepted), rejected_rows=len(rejected), selected_events=len(events), requested_start=start, requested_end=end, class_counts=provenance["class_counts"], missing_features=feature_matrix(accepted, settings.features).isna().sum().to_dict(), model_path=metadata["model_path"], model_sha256=metadata["model_sha256"], metrics=evaluation["metrics"], reload_predictions_exact=True, inputs_unchanged=True)
        log_event(directory, run_id, "Training completed", training_rows=len(accepted), rejected_rows=len(rejected), evaluation_scope="IN_SAMPLE")
    except Exception as exc:
        summary.update(execution_status="FAILED", error=f"{type(exc).__name__}: {exc}")
        log_event(directory, run_id, "Training failed", error=summary["error"])
        raise
    finally:
        summary["duration_seconds"] = perf_counter() - started
        summary["artifact_inventory"] = [fingerprint(path, content=True) for path in sorted(directory.rglob("*")) if path.is_file()]
        write_json(directory / "training_summary.json", summary)
    return {**summary, "manifest_path": str(directory / "training_summary.json")}


def run_rf_predict(model_path: Path, events_path: Path, *, output: Path | None = None, debug: bool = False) -> dict:
    inputs = [fingerprint(path, content=True) for path in (model_path, model_path.parent / "model_metadata.json", events_path)]
    model, metadata, settings = load_model(model_path)
    events = prepare_events(read_events(events_path), metadata["security"])
    run_id = uuid4().hex
    directory = (output or ROOT / "reports/test_artifacts/predictions" / metadata["security"] / run_id).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    summary = {"run_id": run_id, "model_id": metadata["model_id"], "security": metadata["security"], "execution_status": "STARTED", "live_ready": False, "evaluation_status": "NOT_RUN_NO_LABEL_EVALUATION", "input_fingerprints": inputs}
    try:
        log_event(directory, run_id, "Prediction started", events=len(events))
        predicted = predict_rf(model, events, settings.features)
        result = pd.concat([events, predicted], axis=1)
        result["model_id"] = metadata["model_id"]
        result["prediction_created_at"] = datetime.now(timezone.utc).isoformat()
        matrix = feature_matrix(events, settings.features)
        result["feature_values_hash"] = [hashlib.sha256(json.dumps([None if pd.isna(value) else float(value) for value in row], separators=(",", ":"), allow_nan=False).encode()).hexdigest() for row in matrix.to_numpy()]
        path = directory / "predictions.csv"
        result.to_csv(path, index=False, mode="x")
        if debug:
            matrix.head(10000).to_csv(directory / "debug_features.csv", index=False, mode="x")
        verify_fingerprints(inputs)
        summary.update(execution_status="COMPLETED", output_path=str(path), output_rows=len(result), output_sha256=file_sha256(path), inputs_unchanged=True)
        log_event(directory, run_id, "Prediction completed", output_rows=len(result))
    except Exception as exc:
        summary.update(execution_status="FAILED", error=f"{type(exc).__name__}: {exc}")
        log_event(directory, run_id, "Prediction failed", error=summary["error"])
        raise
    finally:
        summary["duration_seconds"] = perf_counter() - started
        write_json(directory / "prediction_summary.json", summary)
    return summary

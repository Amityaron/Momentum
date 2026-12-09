"""Annual RF training from SQL event rows, never directly from Books/Deals."""
from datetime import datetime, timezone
import json
from uuid import uuid4

import pandas as pd
import yaml

from production.database.repositories import encode, payload_hash
from production.model_registry import ModelRegistry
from production.rf_dataset import feature_matrix, prepare_events
from production.rf_evaluation import evaluate_rf
from production.rf_model import predict_rf, train_rf
from production.runtime.config import resolve
from production.security_identity import artifact_key
from production.model_artifacts import export_evaluation, load_model, save_model


def training_events(events, config):
    if events.empty:
        raise ValueError("No Outliers exist in the requested SQL training window")
    frame = events.copy()
    if "event_status" in frame:
        approved = frame.get("training_include_cancelled", pd.Series(False, index=frame.index)).eq(True)
        frame = frame.loc[frame["event_status"].ne("CANCELLED") | approved].copy()
    target = pd.to_numeric(frame[config.rf.target], errors="raise")
    rejected = frame.loc[~target.isin([-2, 0, 2])].copy()
    frame = frame.loc[target.isin([-2, 0, 2])].copy()
    # Prefer the exact latest saved live feature snapshot over recomputation.
    if "feature_values_json" in frame:
        for index, value in frame["feature_values_json"].items():
            if value is not None and pd.notna(value):
                snapshot = json.loads(value) if isinstance(value, str) else value
                for name in config.rf.features:
                    if name in snapshot:
                        frame.loc[index, name] = snapshot[name]
                    elif name not in frame:
                        raise ValueError(f"Saved live event lacks selected feature {name}")
    if config.raw.get("shared_outliers"):
        from production.security_identity import tag_events
        frame = tag_events(frame, config.security)
    frame = prepare_events(frame, config.security)
    if len(frame) < config.raw["min_training_rows"]:
        raise ValueError("Too few labelled SQL events, the previous active model is retained")
    feature_matrix(frame, config.rf.features, training=True)
    frame[config.rf.target] = pd.to_numeric(frame[config.rf.target]).astype(int)
    return frame, rejected


def train_from_sql(repository, config, day, now, activate=True):
    with repository.lock("training"):
        return _train_from_sql(repository, config, day, now, activate)


def _train_from_sql(repository, config, day, now, activate):
    from training.stage_preparation import require_stage_preparation
    require_stage_preparation(repository, config)
    start, end = config.training_window(day)
    events = repository.events(start, end)
    repository.connection.rollback()
    eligible = getattr(config, "eligible_training_dates", None)
    if eligible is not None and not events.empty:
        events = events.loc[pd.to_datetime(events["target_date"]).dt.strftime("%Y-%m-%d").isin(eligible)].copy()
    accepted, rejected = training_events(events, config)
    identity = uuid4().hex
    directory = resolve(config.raw["model_root"]) / artifact_key(config.security) / identity
    directory.mkdir(parents=True, exist_ok=False)
    summary = {"model_id": identity, "security": config.security, "source": "MYSQL_OUTLIERS", "window_start": str(start), "window_end_exclusive": str(end), "actual_first_date": str(accepted["target_date"].min()), "actual_last_date": str(accepted["target_date"].max()), "training_dates": int(accepted["target_date"].nunique()), "coverage_status": "EVENT_COVERAGE_ONLY_NOT_SOURCE_COMPLETENESS", "training_rows": len(accepted), "rejected_rows": len(rejected), "live_ready": False, "evaluation_scope": "IN_SAMPLE", "status": "STARTED"}
    try:
        model = train_rf(accepted, config.rf)
        predicted = predict_rf(model, accepted, config.rf.features)
        evaluation = evaluate_rf(accepted[config.rf.target], predicted["RF_prediction"])
        policies = accepted.get("feature_policy", pd.Series("legacy_full_dataset", index=accepted.index)).value_counts(dropna=False).to_dict()
        provenance = {"source": "MYSQL_OUTLIERS", "database": config.db.database, "table": config.tables["outliers"], "window_start": str(start), "window_end_exclusive": str(end), "data_sha256": payload_hash(accepted.to_dict("records")), "feature_policies": policies, "training_rows": len(accepted)}
        if config.raw.get("shared_outliers"):
            provenance["outliers_source_security"] = config.source_security
            summary["outliers_source_security"] = config.source_security
        if config.raw.get("calculation_contract"):
            provenance["calculation_contract"] = config.raw["calculation_contract"]
        save_model(model, config.rf, config.security, identity, directory, provenance)
        export_evaluation(directory / "reports", evaluation)
        accepted.to_csv(directory / "training_dataset.csv", index=False)
        rejected.to_csv(directory / "reports/rejected_events.csv", index=False)
        pd.concat([accepted, predicted], axis=1).to_csv(directory / "training_predictions.csv", index=False)
        (directory / "runtime.yaml").write_text(yaml.safe_dump(config.raw, sort_keys=False), encoding="utf-8")
        restored, _, _ = load_model(directory / "model.joblib")
        pd.testing.assert_frame_equal(predicted, predict_rf(restored, accepted, config.rf.features), check_exact=True)
        summary.update(status="COMPLETED", metrics=evaluation["metrics"], feature_policies=policies, model_path=str(directory / "model.joblib"), reload_exact=True)
        if activate:
            ModelRegistry(repository, config).activate(directory / "model.joblib", now)
        summary["activated"] = activate
        summary["recorded_at"] = datetime.now(timezone.utc).isoformat()
        with repository.transaction():
            repository.put_state("last_training", summary, now)
        return summary
    except Exception as exc:
        summary.update(status="FAILED", error_type=type(exc).__name__)
        raise
    finally:
        summary.setdefault("recorded_at", datetime.now(timezone.utc).isoformat())
        (directory / "training_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

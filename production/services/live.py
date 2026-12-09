"""One transaction per received-data snapshot, with restart-safe event revisions."""
from datetime import datetime, timedelta
from time import perf_counter
from uuid import uuid4

import pandas as pd

from production.database.readers import read_pair
from production.database.repositories import payload_hash
from production.model_registry import ModelRegistry
from production.realtime.processor import process_snapshot
from production.rf_model import predict_rf
from production.security_identity import tag_events
from production.realtime.prediction_inputs import IMMEDIATE_POLICY, prediction_inputs
from production.realtime.delayed_prediction import DELAYED_POLICY, prediction_due_at, prediction_session_open, refresh_prediction_prices
from production.realtime.live_events import TRACKING_SLOT, expire_before_publication, mark_published, select_live_events


def confirmed_events(events):
    """Only volume events with movement confirmation are eligible for publication."""
    return [event for event in events if event.get("event_status") == "CONFIRMED"]


def live_cycle(repository, config, now, registry=None, source_reader=None, tracking_session=None):
    if config.security.endswith("**"):
        raise ValueError("Starred predictions must use the shared source event workflow")
    if not prediction_session_open(config, now):
        return {"status": "OUTSIDE_SESSION", "security": config.security}
    started = perf_counter()
    with repository.lock("live"):
        start = config.source_history_start(now.date())
        sources = (source_reader or read_pair)(repository.connection, config, start, now + timedelta(microseconds=1))
        if any(frame.empty for frame in sources.values()):
            return {"status": "WAITING_FOR_SOURCES", "source_rows": {name: len(frame) for name, frame in sources.items()}}
        registry = registry or ModelRegistry(repository, config)
        bundle = registry.active()
        if bundle is None:
            raise ValueError("No trained model is configured for this security")
        if bundle is not None:
            provenance = bundle[1].get("provenance", {})
            last = provenance.get("last_date")
            if last is None and provenance.get("window_end_exclusive"):
                last = pd.Timestamp(provenance["window_end_exclusive"]) - pd.Timedelta(days=1)
            if last is not None and pd.Timestamp(last).date() >= now.date():
                raise ValueError("Live predictions require a model trained before the prediction date")
        repository.connection.rollback()
        try:
            minutes, candidates = process_snapshot(sources["books"], sources["deals"], config, now)
            candidates = tag_events(candidates, config.security)
        except ValueError as exc:
            if str(exc).startswith(("Insufficient eligible Book history for current-day Stage", "No eligible Books for this snapshot")):
                return {"status": "WAITING_FOR_STAGE_HISTORY", "security": config.security, "reason": str(exc)}
            raise
        observed_at = max(now, config.now())
        changed = predicted = imputed = waiting = 0
        policy = DELAYED_POLICY if config.raw.get("prediction_delay_minutes", 2) else IMMEDIATE_POLICY
        if tracking_session is None:
            if not hasattr(repository, "_live_tracking_session"):
                repository._live_tracking_session = uuid4().hex
            tracking_session = repository._live_tracking_session
        with repository.transaction():
            selection = select_live_events(repository.get_state(TRACKING_SLOT), candidates if config.during_market(now) else [], config, now, observed_at, tracking_session)
            events = selection.events
            for event in events:
                if expire_before_publication(selection.state, event, config, max(observed_at, config.now())):
                    selection.expired += 1
                    continue
                if repository.has_prediction(event):
                    revision, updated, _ = repository.save_event(event, observed_at, policy)
                    changed += int(updated)
                    mark_published(selection.state, event)
                    continue
                entry = selection.state["tracked"][str(int(event["event_id"]))]
                due = prediction_due_at(event, config)
                if pd.Timestamp(now) < due:
                    revision, updated, features = repository.save_event(event, observed_at, policy)
                    changed += int(updated)
                    entry.update(phase="WAITING_PREDICTION", event=event, prediction_due_at=due.isoformat())
                    waiting += 1
                    continue
                if config.raw.get("prediction_delay_minutes", 2):
                    event = refresh_prediction_prices(event, minutes, config, now)
                revision, updated, features = repository.save_event(event, observed_at, policy)
                changed += int(updated)
                model, metadata, settings = bundle
                frame, missing = prediction_inputs([event], settings.features)
                values = predict_rf(model, frame, settings.features).iloc[0]
                publication_time = max(observed_at, config.now())
                if repository.save_prediction(event, revision, features, values, metadata, publication_time, policy):
                    predicted += 1
                    imputed += missing
                elif not repository.has_prediction(event):
                    raise RuntimeError("Outlier cannot commit without its prediction")
                mark_published(selection.state, event)
            repository.put_state(TRACKING_SLOT, selection.state, observed_at)
            cancelled = 0
            repository.put_state("last_live_cycle", {"asof": now.isoformat(), "observed_at": observed_at.isoformat(), "source_rows": {kind: len(frame) for kind, frame in sources.items()}, "source_ids_digest": {kind: payload_hash(frame["source_id_key"].tolist()) for kind, frame in sources.items()}, "events": len(events)}, observed_at)
        return {"status": "INITIALIZED" if selection.initialized else "COMPLETED", "security": config.security, "events": len(events), "pending_confirmation": sum(entry["phase"] == "OPEN" for entry in selection.state["tracked"].values()), "ignored_historical_events": selection.ignored_history, "expired_unpublished_events": selection.expired, "newly_confirmed_events": selection.newly_confirmed, "changed": changed, "predictions": predicted, "pending_price_inputs": 0, "pending_prediction_delay": waiting, "imputed_predictions": imputed, "cancelled": cancelled, "model_id": bundle[1]["model_id"] if bundle else None, "feature_policy": policy, "live_ready": False, "warning": "Available-prefix testing policy. Historical model parity and source arrival semantics are not certified", "duration_seconds": perf_counter() - started}

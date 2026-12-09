"""Repair one closed day's Outliers and labels without publishing predictions."""
from datetime import timedelta
import json

import pandas as pd

from momentum_common.sources import SnapshotCache
from production.database.repositories import clean
from production.database.event_identity import DuplicateConfirmation
from production.database.state_events import event_slot
from production.event_features import enrich_event_prices
from production.realtime.processor import outlier_settings, process_snapshot
from production.services.labels import attach_targets, label_deals
from production.services.live import confirmed_events


def preserve_event_identities(events, existing):
    """Keep existing event keys, including older IDs for the same Volume anchor."""
    if existing.empty:
        return events
    if existing["event_id"].duplicated().any():
        raise ValueError("Duplicate Outliers identities must be reviewed before day repair")
    records = existing.to_dict("records")
    by_id = {int(row["event_id"]): row for row in records}
    for event in events:
        anchor = pd.Timestamp(event["event_volume_time"])
        matches = [int(row["event_id"]) for row in records
                   if pd.notna(row.get("event_volume_time")) and pd.Timestamp(row["event_volume_time"]) == anchor]
        if len(matches) > 1:
            raise ValueError(f"Several existing event IDs share Volume anchor {anchor}")
        if matches:
            event["event_id"] = matches[0]
        elif int(event["event_id"]) in by_id:
            old = by_id[int(event["event_id"])].get("event_volume_time")
            if pd.notna(old) and pd.Timestamp(old) != anchor:
                raise ValueError("Existing event ID belongs to another Volume anchor")
    if len({int(row["event_id"]) for row in events}) != len(events):
        raise ValueError("Day repair produced duplicate event identities")
    return events


def persist_repaired_day(repository, config, day, events, labels, existing, now):
    """Update one date atomically. Preserve rows and leave predictions untouched."""
    previous_ids = set(map(int, existing["event_id"])) if not existing.empty else set()
    accepted_ids = set()
    duplicates = 0
    with repository.transaction():
        for event in events:
            event["event_status"] = "HISTORICAL"
            try:
                repository.save_event(event, now, "closed_day_repair_v1")
            except DuplicateConfirmation:
                duplicates += 1
                continue
            accepted_ids.add(int(event["event_id"]))
        current_ids = accepted_ids
        labels = [row for row in labels if int(row["event_id"]) in accepted_ids]
        excluded = sorted(previous_ids - current_ids)
        excluded_labels = [dict(target_date=day, event_id=identity, Y=None, Y_hat=None,
                                target=None, requested=None, actual=None, status="EXCLUDED_AFTER_DAY_REPAIR")
                           for identity in excluded]
        repository.update_labels(labels + excluded_labels, now)
        for identity in excluded:
            slot = event_slot(day, identity)
            metadata = repository.get_state(slot) or {}
            metadata.update(event_status="CANCELLED", labels_status="EXCLUDED_AFTER_DAY_REPAIR",
                            day_repair_reason="Not confirmed in closed-day recomputation", day_repaired_at=now)
            repository.put_state(slot, metadata, now)
        result = dict(date=str(day), existing_rows=len(previous_ids), confirmed_events=len(current_ids),
                      duplicate_confirmation_events=duplicates, accepted_event_ids=sorted(current_ids),
                      inserted_events=len(current_ids-previous_ids), updated_events=len(current_ids & previous_ids),
                      excluded_existing_events=len(excluded), excluded_event_ids=excluded,
                      labelled_events=sum(row["target"] is not None for row in labels),
                      valid_rf_targets=sum(row["target"] in [-2,0,2] for row in labels), predictions_written=0)
        repository.put_state("last_day_repair", result, now)
    return result


def complete_event_prices(events, minutes, config):
    """Recompute price columns from original event fields, never merge them twice."""
    if not events:
        return []
    frame = pd.DataFrame(events)
    generated = [name for name in frame if name.startswith("p_t_") or name.startswith("pct_change_p_t")]
    frame = frame.drop(columns=generated)
    price_rows = minutes[["price_1m"]].rename_axis("time").reset_index()
    price_rows["target_date"] = price_rows["time"].dt.normalize()
    result = enrich_event_prices(frame, price_rows, outlier_settings(config)).to_dict("records")
    for event in result:
        event["event_status"] = "HISTORICAL"
    return result


def repair_day(repository, config, day, directory, emit):
    now = config.now()
    if not config.can_close(day, now):
        raise ValueError("Day repair requires a closed trading date including its close delay")
    close = config.close_time(day)
    directory.mkdir(parents=True, exist_ok=True)
    existing = repository.events(day, day+timedelta(days=1))
    repository.connection.rollback()
    (directory/"existing_outliers_before.json").write_text(json.dumps(clean(existing.to_dict("records")),indent=2,ensure_ascii=False),encoding="utf-8")
    start = config.source_history_start(day)
    emit("DAY_REPAIR_SOURCES_STARTED", "Reading source history for one closed-day repair", source_start=str(start), source_end=str(close))
    pair = SnapshotCache(emit=emit).read(repository.connection,config,start,close+timedelta(microseconds=1))
    repository.connection.rollback()
    emit("DAY_REPAIR_STAGE_STARTED", "Calculating closed-day minute features and Book Stage", source_rows={k:len(v) for k,v in pair.items()})
    minutes, candidates = process_snapshot(pair["books"],pair["deals"],config,close)
    events = preserve_event_identities(confirmed_events(candidates),existing)
    events = complete_event_prices(events, minutes, config)
    daily_deals = pair["deals"].loc[pair["deals"]["created_at"].dt.date == day]
    if daily_deals.empty:
        raise ValueError("Cannot repair a trading date without its Deals")
    emit("DAY_REPAIR_LABELS_STARTED", "Calculating Y and Trend Windows for this date only", date=str(day))
    labelled = label_deals(daily_deals,config)
    labels = attach_targets(pd.DataFrame(events),labelled,config.rf) if events else []
    (directory/"repaired_events.json").write_text(json.dumps(clean(events),indent=2,ensure_ascii=False),encoding="utf-8")
    (directory/"event_labels.json").write_text(json.dumps(clean(labels),indent=2,ensure_ascii=False),encoding="utf-8")
    result = persist_repaired_day(repository,config,day,events,labels,existing,config.now())
    result.update(source_rows={k:len(v) for k,v in pair.items()}, labelled_minutes=len(labelled), directory=str(directory))
    (directory/"day_repair_summary.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    emit("DAY_REPAIR_COMPLETED", "Outliers and labels repaired without prediction writes", **result)
    return result

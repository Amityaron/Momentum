"""Use the original Outliers columns and keep runtime details in the state table."""
import json

import pandas as pd

from production.database.repositories import clean, encode, payload_hash, sql_scalar
from production.event_features import EXPORT_COLUMNS
from production.mysql_connection import quote_identifier
from production.database.prediction_identity import prediction_scope

KEYS = ("security_key", "target_date", "event_id")
OUTLIER_QUOTE_NAMES = {
    "ask_price1": ("ask_price_1", "ask_price1"),
    "bid_price1": ("bid_price_1", "bid_price1"),
}
OPTIONAL_COLUMNS = {"stage_dummy_outlier_or", "stage_dummy_signal_first"}


def event_slot(day, identity):
    return f"event:{pd.Timestamp(day).date()}:{int(identity)}"


def event_states(repository, start, end):
    if repository.excel:
        return repository.excel.scan(f"event:{start}:", f"event:{end}:")
    with repository.connection.cursor() as cursor:
        cursor.execute(f"SELECT slot,value_json FROM {repository.config.table('state')} WHERE security_key=%s AND slot>=%s AND slot<%s", (repository.config.security, f"event:{start}:", f"event:{end}:"))
        return {slot: json.loads(value) for slot, value in cursor.fetchall()}


def load_events(repository, frame, start, end):
    states = event_states(repository, start, end)
    rows = []
    for record in frame.to_dict("records"):
        metadata = states.get(event_slot(record["target_date"], record["event_id"]), {})
        if not metadata and repository.config.raw.get("live_sql_jobs") and is_live_identity(record):
            metadata = {"event_status": "CONFIRMED", "feature_policy": "sql_jobs_source_v1"}
        rows.append(dict(record, **metadata))
    result = pd.DataFrame(rows, columns=list(dict.fromkeys([*frame.columns, *(key for row in rows for key in row), *(key for value in states.values() for key in value)])))
    if "Y_hat_at_p_t_plus_2" not in result:
        result["Y_hat_at_p_t_plus_2"] = None
    if "event_status" not in result:
        result["event_status"] = "HISTORICAL"
    else:
        result["event_status"] = result["event_status"].fillna("HISTORICAL")
    return result


def is_live_identity(record):
    """Recognize the existing volume-minute ID contract for SQL-only live rows."""
    anchor = record.get("event_volume_time")
    if anchor is None or pd.isna(anchor):
        return False
    anchor = pd.Timestamp(anchor)
    return (anchor.normalize() == pd.Timestamp(record["target_date"]).normalize()
            and int(record["event_id"]) == 1000000 + anchor.hour * 60 + anchor.minute)


def existing_columns(repository):
    if not hasattr(repository, "_outlier_columns"):
        with repository.connection.cursor() as cursor:
            cursor.execute("SELECT COLUMN_NAME FROM information_schema.COLUMNS WHERE TABLE_SCHEMA=%s AND TABLE_NAME=%s", (repository.config.db.database, repository.config.tables["outliers"]))
            repository._outlier_columns = {row[0] for row in cursor.fetchall()}
    return repository._outlier_columns


def save_event(repository, event, now, policy):
    features = {name: clean(event.get(name)) for name in repository.config.rf.features}
    fingerprint = payload_hash({"event": event, "features": features, "policy": policy})
    key = (repository.config.security, pd.Timestamp(event["target_date"]).date(), int(event["event_id"]))
    table = repository.config.table("outliers")
    columns = existing_columns(repository)
    with repository.connection.cursor() as cursor:
        cursor.execute(f"SELECT event_id FROM {table} WHERE security_key=%s AND target_date=%s AND event_id=%s FOR UPDATE", key)
        matches = cursor.fetchall()
        if len(matches) > 1:
            raise ValueError("Duplicate Outliers identities must be resolved before live updates")
        slot = event_slot(key[1], key[2])
        previous = repository.get_state(slot) or {}
        if matches and previous.get("event_payload_hash") == fingerprint:
            return int(previous["event_revision"]), False, features
        revision = int(previous.get("event_revision", 0)) + 1
        values = {name: event[name] for name in EXPORT_COLUMNS if name in event and name in columns and name not in {"Y_agg", "Y_hat"}}
        for logical, aliases in OUTLIER_QUOTE_NAMES.items():
            if logical in event:
                values.update({name: event[logical] for name in aliases if name in columns})
        values.update(security_key=key[0], target_date=key[1], event_id=key[2], Y_agg=None, Y_hat=None)
        names = list(values)
        if matches:
            updated = [name for name in names if name not in KEYS]
            assignments = ",".join(f"{quote_identifier(name)}=%s" for name in updated)
            cursor.execute(f"UPDATE {table} SET {assignments} WHERE security_key=%s AND target_date=%s AND event_id=%s", (*[sql_scalar(values[name]) for name in updated], *key))
        else:
            cursor.execute(f"INSERT INTO {table} ({','.join(quote_identifier(name) for name in names)}) VALUES ({','.join(['%s'] * len(names))})", tuple(sql_scalar(values[name]) for name in names))
    metadata = {"event_revision": revision, "event_status": event["event_status"], "feature_policy": policy, "features_observed_at": now, "feature_values_json": encode(features), "event_payload_hash": fingerprint, "labels_status": "PENDING", "Y": None, "Y_hat_at_p_t_plus_2": None}
    repository.put_state(slot, metadata, now)
    repository.watch_event(key)
    return revision, True, features


def cancel_missing(repository, day, active_ids):
    states = event_states(repository, day, pd.Timestamp(day).date() + pd.Timedelta(days=1))
    missing = [(slot, metadata) for slot, metadata in states.items() if metadata.get("event_status") in {"PRELIMINARY", "CONFIRMED"} and int(slot.rsplit(":", 1)[1]) not in active_ids]
    with repository.connection.cursor() as cursor:
        for slot, metadata in missing:
            metadata.update(event_status="CANCELLED", event_revision=int(metadata["event_revision"]) + 1, event_payload_hash=None)
            repository.put_state(slot, metadata, repository.config.now())
            scope, parameters = prediction_scope(repository.config)
            cursor.execute(f"UPDATE {repository.config.table('predictions')} SET status='RETRACTED' WHERE {scope} AND target_date=%s AND event_id=%s AND status='ACTIVE'", (*parameters, day, int(slot.rsplit(":", 1)[1])))
            repository.watch_predictions((repository.config.security, day, int(slot.rsplit(":", 1)[1])))
    return len(missing)


def update_labels(repository, rows, now):
    with repository.connection.cursor() as cursor:
        for row in rows:
            cursor.execute(f"UPDATE {repository.config.table('outliers')} SET Y_agg=%s,Y_hat=%s WHERE security_key=%s AND target_date=%s AND event_id=%s", (row["Y"], row["Y_hat"], repository.config.security, row["target_date"], row["event_id"]))
            slot = event_slot(row["target_date"], row["event_id"])
            metadata = repository.get_state(slot) or {"event_status": "HISTORICAL", "feature_policy": "legacy_full_dataset"}
            forward_target = row["target"] if repository.config.rf.target == "Y_hat_at_p_t_plus_2" else None
            metadata.update(Y=row["Y"], Y_hat_at_p_t_plus_2=forward_target, rf_target_requested_time=row["requested"], rf_target_actual_time=row["actual"], labels_status=row["status"], labels_updated_at=now)
            if repository.config.rf.target == "Y_hat":
                metadata.update(rf_target_name="Y_hat", rf_target_value=row["target"])
            repository.put_state(slot, metadata, now)
            repository.watch_event((repository.config.security, row["target_date"], row["event_id"]))

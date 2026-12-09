"""Transactional event revisions, immutable prediction snapshots and runtime state."""
from contextlib import contextmanager
from datetime import date, datetime
from decimal import Decimal
import hashlib
import json

import numpy as np
import pandas as pd

from production.event_features import EXPORT_COLUMNS
from production.security_identity import source_security
from production.database.prediction_identity import prediction_flag, prediction_scope
from production.mysql_connection import quote_identifier


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    if isinstance(value, Decimal):
        value = float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def encode(value):
    return json.dumps(clean(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def payload_hash(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def sql_scalar(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


class RuntimeRepository:
    def __init__(self, connection, config):
        self.connection, self.config = connection, config
        self.excel = None
        if config.raw.get("state_backend") == "excel":
            from production.excel_state import ExcelState
            from production.runtime.config import resolve
            self.excel = ExcelState(resolve(config.raw["state_file"]), config.security, connection)

    @contextmanager
    def lock(self, purpose):
        name = "momentum_" + payload_hash([self.config.db.database, self.config.security, purpose])[:50]
        with self.connection.cursor() as cursor:
            cursor.execute("SELECT GET_LOCK(%s,0)", (name,))
            if cursor.fetchone()[0] != 1:
                raise RuntimeError(f"Another runtime process holds the {purpose} lock")
        try:
            yield
        finally:
            self.connection.rollback()
            with self.connection.cursor() as cursor:
                cursor.execute("SELECT RELEASE_LOCK(%s)", (name,))

    @contextmanager
    def transaction(self):
        self.connection.rollback()
        if self.excel:
            self.excel.begin()
        commit_attempted = False
        try:
            if self.excel:
                self.connection.rollback()
            if self.config.raw.get("outlier_metadata_storage") == "state":
                with self.connection.cursor() as cursor:
                    cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            self.connection.begin()
            yield
            if self.excel:
                self.excel.prepare()
            commit_attempted = True
            self.connection.commit()
            if self.excel:
                self.excel.commit()
        except BaseException:
            try:
                self.connection.rollback()
            finally:
                if self.excel and not commit_attempted:
                    self.excel.abort()
            raise
        finally:
            if self.excel:
                self.excel.release()

    def get_state(self, slot):
        if self.excel:
            return self.excel.get(slot)
        with self.connection.cursor() as cursor:
            cursor.execute(f"SELECT value_json FROM {self.config.table('state')} WHERE security_key=%s AND slot=%s", (self.config.security, slot))
            row = cursor.fetchone()
        return json.loads(row[0]) if row else None

    def put_state(self, slot, value, now):
        if self.excel:
            return self.excel.put(slot, value, now)
        with self.connection.cursor() as cursor:
            cursor.execute(f"INSERT INTO {self.config.table('state')} (security_key,slot,value_json,updated_at) VALUES (%s,%s,%s,%s) ON DUPLICATE KEY UPDATE value_json=VALUES(value_json),updated_at=VALUES(updated_at)", (self.config.security, slot, encode(value), now))

    def events(self, start, end):
        owner = getattr(self.config, "event_config", self.config)
        if owner.security != self.config.security:
            return RuntimeRepository(self.connection, owner).events(start, end)
        with self.connection.cursor() as cursor:
            cursor.execute(f"SELECT * FROM {self.config.table('outliers')} WHERE security_key=%s AND target_date>=%s AND target_date<%s ORDER BY target_date,event_id", (self.config.security, start, end))
            rows = cursor.fetchall()
            columns = [field[0] for field in cursor.description]
        frame = pd.DataFrame(rows, columns=columns)
        if self.config.raw.get("outlier_metadata_storage") == "state":
            from production.database.state_events import load_events
            return load_events(self, frame, start, end)
        return frame

    def save_event(self, event, now, feature_policy):
        """Called inside the live transaction. Labels remain independent of features."""
        if self.config.security.endswith("**"):
            raise ValueError("Only the source owner may write shared Outliers")
        from production.database.event_identity import require_confirmation_owner
        require_confirmation_owner(self, event)
        if self.config.raw.get("outlier_metadata_storage") == "state":
            from production.database.state_events import save_event
            return save_event(self, event, now, feature_policy)
        features = {name: clean(event.get(name)) for name in self.config.rf.features}
        fingerprint = payload_hash({"event": event, "features": features, "policy": feature_policy})
        key = (self.config.security, pd.Timestamp(event["target_date"]).date(), int(event["event_id"]))
        table = self.config.table("outliers")
        with self.connection.cursor() as cursor:
            cursor.execute(f"SELECT event_revision,event_payload_hash FROM {table} WHERE security_key=%s AND target_date=%s AND event_id=%s FOR UPDATE", key)
            previous = cursor.fetchone()
            if previous and previous[1] == fingerprint:
                return int(previous[0]), False, features
            revision = int(previous[0]) + 1 if previous else 1
            values = {name: event[name] for name in EXPORT_COLUMNS if name in event and name not in {"Y_agg", "Y_hat"}}
            values.update(security_key=key[0], target_date=key[1], event_id=key[2], event_revision=revision, event_status=event["event_status"], feature_policy=feature_policy, features_observed_at=now, feature_values_json=encode(features), event_payload_hash=fingerprint, labels_status="PENDING", labels_updated_at=None, rf_target_requested_time=None, rf_target_actual_time=None, Y=None, Y_agg=None, Y_hat=None, Y_hat_at_p_t_plus_2=None)
            names = list(values)
            sql_names = ",".join(quote_identifier(name) for name in names)
            assignments = ",".join(f"{quote_identifier(name)}=VALUES({quote_identifier(name)})" for name in names if name not in {"security_key", "target_date", "event_id"})
            params = [sql_scalar(values[name]) for name in names]
            cursor.execute(f"INSERT INTO {table} ({sql_names}) VALUES ({','.join(['%s'] * len(names))}) ON DUPLICATE KEY UPDATE {assignments}", tuple(params))
            return revision, True, features

    def save_prediction(self, event, revision, features, predicted, metadata, now, policy):
        # Live callers hold the per-security lock and the Outliers row lock.
        if self.has_prediction(event):
            return False
        physical = source_security(self.config.security)
        flag = prediction_flag(self.config)
        snapshot = dict(event, security_key=physical, model_security_key=self.config.security, no_2_minutes=flag)
        day = pd.Timestamp(event["target_date"]).date()
        event_id = int(event["event_id"])
        columns = ("security_key", "target_date", "event_id", "event_revision", "model_id",
                   "prediction_time", "signal", "probability_minus_2", "probability_0",
                   "probability_2", "feature_values_json", "event_snapshot_json",
                   "feature_policy", "no_2_minutes")
        params = (physical, day, event_id, revision, metadata["model_id"], now,
                  int(predicted["RF_prediction"]), float(predicted["RF_probability_-2"]),
                  float(predicted["RF_probability_0"]), float(predicted["RF_probability_2"]),
                  encode(features), encode(snapshot), policy, flag)
        with self.connection.cursor() as cursor:
            if self.config.raw.get("live_sql_jobs"):
                columns += ("outlier_ask_price_1", "outlier_bid_price_1", "ask_price_1", "bid_price_1")
                params += self.prediction_quotes(cursor, physical, day, event_id, now)
            names = ",".join(quote_identifier(name) for name in columns)
            placeholders = ",".join(["%s"] * len(columns))
            cursor.execute(
                f"INSERT INTO {self.config.table('predictions')} ({names}) VALUES ({placeholders}) "
                "ON DUPLICATE KEY UPDATE prediction_id=prediction_id", params,
            )
        if not self.has_prediction(event):
            raise ValueError("The SQL prediction unique index rejected this model variant. Review its no_2_minutes identity")
        self.watch_predictions((self.config.security, pd.Timestamp(event["target_date"]).date(), int(event["event_id"])))
        return True

    def prediction_quotes(self, cursor, physical, day, event_id, prediction_time):
        from production.database.state_events import OUTLIER_QUOTE_NAMES, existing_columns
        columns = existing_columns(self)
        expressions = []
        for aliases in OUTLIER_QUOTE_NAMES.values():
            available = [f"o.{quote_identifier(name)}" for name in aliases if name in columns]
            expressions.append(f"COALESCE({', '.join(available)})" if len(available) > 1
                               else next(iter(available), "NULL"))
        outlier_quotes = ", ".join(expressions)
        book = self.config.sources["books"]
        table = f"{quote_identifier(self.config.db.database)}.{quote_identifier(book.table)}"
        security = quote_identifier(book.security_column)
        identity = quote_identifier(book.id_column)
        ask = quote_identifier(book.aliases.get("ask_price_1", "ask_price_1"))
        bid = quote_identifier(book.aliases.get("bid_price_1", "bid_price_1"))
        cursor.execute(
            f"SELECT {outlier_quotes}, b.ask_price, b.bid_price "
            f"FROM {self.config.table('outliers')} AS o "
            f"LEFT JOIN (SELECT {ask} AS ask_price, {bid} AS bid_price FROM {table} "
            f"WHERE {security}=%s AND created_at >= %s AND created_at <= %s "
            f"ORDER BY created_at DESC, {identity} DESC LIMIT 1) AS b ON 1=1 "
            "WHERE o.security_key=%s AND o.target_date=%s AND o.event_id=%s",
            (book.source_security(physical), prediction_time.date(), prediction_time,
             physical, day, event_id),
        )
        row = cursor.fetchone()
        if row is None:
            raise ValueError("Prediction quote lookup requires a saved Outliers row")
        return tuple(row)

    def lock_source_event(self, event):
        """Require the canonical source row before inserting a profile prediction."""
        from production.security_identity import source_security
        key = (source_security(self.config.security), pd.Timestamp(event["target_date"]).date(), int(event["event_id"]))
        with self.connection.cursor() as cursor:
            cursor.execute(f"SELECT event_id FROM {self.config.table('outliers')} WHERE security_key=%s AND target_date=%s AND event_id=%s FOR UPDATE", key)
            if len(cursor.fetchall()) != 1:
                raise ValueError("A prediction requires exactly one canonical source Outliers row")

    def watch_event(self, key):
        if self.excel:
            self.excel.watch(f"SELECT * FROM {self.config.table('outliers')} WHERE security_key=%s AND target_date=%s AND event_id=%s", key)

    def watch_predictions(self, key):
        if self.excel:
            scope, parameters = prediction_scope(self.config)
            self.excel.watch(f"SELECT * FROM {self.config.table('predictions')} WHERE {scope} AND target_date=%s AND event_id=%s ORDER BY prediction_id", (*parameters, key[1], key[2]))

    def has_prediction(self, event):
        scope, parameters = prediction_scope(self.config)
        with self.connection.cursor() as cursor:
            cursor.execute(f"SELECT 1 FROM {self.config.table('predictions')} WHERE {scope} AND target_date=%s AND event_id=%s LIMIT 1", (*parameters, pd.Timestamp(event["target_date"]).date(), int(event["event_id"])))
            return cursor.fetchone() is not None

    def cancel_missing(self, day, active_ids):
        if self.config.raw.get("outlier_metadata_storage") == "state":
            from production.database.state_events import cancel_missing
            return cancel_missing(self, day, active_ids)
        table = self.config.table("outliers")
        with self.connection.cursor() as cursor:
            cursor.execute(f"SELECT event_id FROM {table} WHERE security_key=%s AND target_date=%s AND event_status IN ('PRELIMINARY','CONFIRMED') FOR UPDATE", (self.config.security, day))
            missing = [row[0] for row in cursor.fetchall() if row[0] not in active_ids]
            for identity in missing:
                cursor.execute(f"UPDATE {table} SET event_status='CANCELLED',event_revision=event_revision+1,event_payload_hash=NULL WHERE security_key=%s AND target_date=%s AND event_id=%s", (self.config.security, day, identity))
                scope, parameters = prediction_scope(self.config)
                cursor.execute(f"UPDATE {self.config.table('predictions')} SET status='RETRACTED' WHERE {scope} AND target_date=%s AND event_id=%s AND status='ACTIVE'", (*parameters, day, identity))
        return len(missing)

    def update_labels(self, rows, now):
        if self.config.security.endswith("**"):
            raise ValueError("Shared labels must be updated by the canonical source owner")
        if self.config.raw.get("outlier_metadata_storage") == "state":
            from production.database.state_events import update_labels
            return update_labels(self, rows, now)
        with self.connection.cursor() as cursor:
            for row in rows:
                cursor.execute(f"UPDATE {self.config.table('outliers')} SET Y=%s,Y_agg=%s,Y_hat=%s,Y_hat_at_p_t_plus_2=%s,rf_target_requested_time=%s,rf_target_actual_time=%s,labels_status=%s,labels_updated_at=%s WHERE security_key=%s AND target_date=%s AND event_id=%s", (row["Y"], row["Y"], row["Y_hat"], row["target"] if self.config.rf.target == "Y_hat_at_p_t_plus_2" else None, row["requested"], row["actual"], row["status"], now, self.config.security, row["target_date"], row["event_id"]))

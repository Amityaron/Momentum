"""Exercise existing-column event writes and atomic label state on a local database."""
from datetime import date, datetime
import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytest

from production.database.repositories import RuntimeRepository
from production.rf_dataset import RFSettings


class Cursor:
    def __init__(self, connection):
        self.connection = connection
        self.cursor = connection.database.cursor()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.cursor.close()

    @property
    def description(self):
        return self.cursor.description

    def execute(self, sql, parameters=()):
        self.connection.calls.append(sql)
        if sql.startswith("SET TRANSACTION"):
            return
        sql = sql.replace(" FOR UPDATE", "").replace("%s", "?")
        sql = sql.replace("ON DUPLICATE KEY UPDATE value_json=VALUES(value_json),updated_at=VALUES(updated_at)", "ON CONFLICT(security_key,slot) DO UPDATE SET value_json=excluded.value_json,updated_at=excluded.updated_at")
        parameters = tuple(value.isoformat() if isinstance(value, (date, datetime)) else value for value in parameters)
        self.cursor.execute(sql, parameters)

    def fetchall(self):
        return self.cursor.fetchall()

    def fetchone(self):
        return self.cursor.fetchone()


class Connection:
    def __init__(self):
        self.database = sqlite3.connect(":memory:")
        self.calls = []

    def cursor(self):
        return Cursor(self)

    def rollback(self):
        self.database.rollback()

    def begin(self):
        self.database.execute("BEGIN")

    def commit(self):
        self.database.commit()


@pytest.fixture
def repository():
    connection = Connection()
    connection.database.execute("CREATE TABLE outliers (security_key TEXT, target_date TEXT, event_id INTEGER, event_start TEXT, event_end TEXT, diff1 REAL, Y_agg INTEGER, Y_hat INTEGER)")
    connection.database.execute("CREATE TABLE state (security_key TEXT, slot TEXT, value_json TEXT, updated_at TEXT, PRIMARY KEY(security_key,slot))")
    connection.database.execute("CREATE TABLE predictions (security_key TEXT, target_date TEXT, event_id INTEGER, status TEXT, no_2_minutes INTEGER DEFAULT 0)")
    config = SimpleNamespace(raw={"outlier_metadata_storage": "state"}, security="00662577", rf=RFSettings(), table=lambda name: {"outliers": "outliers", "state": "state", "predictions": "predictions"}[name], now=lambda: datetime(2026, 11, 5, 12))
    result = RuntimeRepository(connection, config)
    result._outlier_columns = {row[1] for row in connection.database.execute("PRAGMA table_info(outliers)")}
    return result


def event():
    return {"target_date": pd.Timestamp("2026-11-05"), "event_id": 1000660, "event_start": pd.Timestamp("2026-11-05 11:00"), "event_end": pd.Timestamp("2026-11-05 11:01"), "event_status": "PRELIMINARY", "diff1": -3.0}


def test_insert_restart_update_without_extra_columns_or_duplicate_rows(repository):
    source = event()
    now = datetime(2026, 11, 5, 12)
    with repository.transaction():
        assert repository.save_event(source, now, "test")[:2] == (1, True)
    with repository.transaction():
        assert repository.save_event(source, now, "test")[:2] == (1, False)
    source["diff1"] = -7.0
    with repository.transaction():
        assert repository.save_event(source, now, "test")[:2] == (2, True)
    row = repository.connection.database.execute("SELECT diff1,Y_agg,Y_hat FROM outliers").fetchone()
    assert row == (-7.0, None, None)
    assert repository.connection.database.execute("SELECT COUNT(*) FROM outliers").fetchone()[0] == 1
    assert not any(sql.startswith("ALTER") for sql in repository.connection.calls)


def test_label_update_preserves_features_and_keeps_target_distinct(repository):
    now = datetime(2026, 11, 5, 12)
    with repository.transaction():
        repository.save_event(event(), now, "test")
    label = {"target_date": date(2026, 11, 5), "event_id": 1000660, "Y": -1, "Y_hat": 0, "target": 2, "requested": now, "actual": now, "status": "COMPLETE"}
    with repository.transaction():
        repository.update_labels([label], now)
    row = repository.events(date(2026, 11, 5), date(2026, 11, 6)).iloc[0]
    assert row["Y_agg"] == -1 and row["Y_hat"] == 0
    assert row["Y_hat_at_p_t_plus_2"] == 2 and row["diff1"] == -3
    assert row["labels_status"] == "COMPLETE"


def test_business_row_and_metadata_rollback_together(repository):
    with pytest.raises(ValueError):
        with repository.transaction():
            repository.save_event(event(), datetime(2026, 11, 5, 12), "test")
            raise ValueError("rollback")
    assert repository.connection.database.execute("SELECT COUNT(*) FROM outliers").fetchone()[0] == 0
    assert repository.connection.database.execute("SELECT COUNT(*) FROM state").fetchone()[0] == 0


def test_cancelled_live_event_is_retracted_without_removing_history(repository):
    now = datetime(2026, 11, 5, 12)
    with repository.transaction():
        repository.save_event(event(), now, "test")
        repository.connection.database.execute("INSERT INTO predictions (security_key,target_date,event_id,status) VALUES ('00662577','2026-11-05',1000660,'ACTIVE')")
    with repository.transaction():
        assert repository.cancel_missing(date(2026, 11, 5), set()) == 1
    assert repository.connection.database.execute("SELECT COUNT(*) FROM outliers").fetchone()[0] == 1
    assert repository.connection.database.execute("SELECT status FROM predictions").fetchone()[0] == "RETRACTED"
    assert repository.events(date(2026, 11, 5), date(2026, 11, 6)).iloc[0]["event_status"] == "CANCELLED"


@pytest.mark.parametrize("backend,expected", [("sql", 1), ("excel", 0)])
def test_existing_business_tables_never_generate_alter_statements(backend, expected):
    from production.database.schema import schema_plan
    from production.event_features import EXPORT_COLUMNS
    class MetadataCursor:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def execute(self, sql, parameters=()):
            if "information_schema.COLUMNS" in sql:
                self.rows = [("outliers", name) for name in EXPORT_COLUMNS if name not in {"stage_dummy_outlier_or", "stage_dummy_signal_first"}]
                self.rows.append(("predictions", "event_snapshot_json"))
            elif "AS duplicates" in sql:
                self.rows = [(0,)]
            else:
                self.rows = []
        def fetchall(self):
            return self.rows
        def fetchone(self):
            return self.rows[0]
    connection = SimpleNamespace(cursor=MetadataCursor, rollback=lambda: None)
    config = SimpleNamespace(raw={"outlier_metadata_storage": "state", "state_backend": backend}, db=SimpleNamespace(database="bulldog"), tables={"outliers": "outliers", "predictions": "predictions", "state": "state"}, table=lambda name: name)
    statements = schema_plan(connection, config)
    assert len(statements) == expected
    if statements:
        assert statements[0].startswith("CREATE TABLE state")
    assert not any("ALTER" in statement for statement in statements)

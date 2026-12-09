"""SQL contracts, read bounds and available-prefix checks with local fixtures."""
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from test_pipeline import tiny_inputs
from production.data_reader import CsvDataReader
from production.database.readers import read_source
from production.database.repositories import RuntimeRepository, encode
from production.database.schema import schema_plan
from production.runtime.config import ROOT, RuntimeConfig, Source


def runtime(tmp_path):
    path = tiny_inputs(tmp_path)
    raw = yaml.safe_load((ROOT / "tests/fixtures/config/runtime00662577.yaml").read_text())
    raw["outlier_metadata_storage"] = "columns"
    raw["state_backend"] = "sql"
    raw["tables"]["state"] = "momentum_runtime_state"
    database = tmp_path / "mysql.yaml"
    database.write_text(yaml.safe_dump({"host": "localhost", "user": "test", "database": "bulldog", "table": "momentum_outliers"}))
    raw["db_config"] = str(database)
    raw["calculation_config"] = str(path)
    target = tmp_path / "runtime.yaml"
    target.write_text(yaml.safe_dump(raw))
    return RuntimeConfig(target), path


class Cursor:
    def __init__(self, connection):
        self.connection = connection
        self.description = [(key,) for key in connection.columns]
        self.result = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def execute(self, sql, params=()):
        self.connection.calls.append((sql, params))
        if sql.startswith("SELECT *"):
            self.result = list(self.connection.rows)
        elif "GET_LOCK" in sql or "RELEASE_LOCK" in sql:
            self.result = [(1,)]
        elif "SELECT event_revision" in sql:
            self.result = self.connection.previous
        else:
            self.result = []

    def fetchmany(self, size):
        result, self.result = self.result[:size], self.result[size:]
        return result

    def fetchall(self):
        return self.result

    def fetchone(self):
        return self.result[0] if self.result else None


class Connection:
    def __init__(self, columns=(), rows=()):
        self.columns, self.rows = columns, rows
        self.calls = []
        self.previous = []
        self.commits = self.rollbacks = 0

    def cursor(self):
        return Cursor(self)

    def begin(self):
        self.calls.append(("BEGIN", ()))

    def rollback(self):
        self.rollbacks += 1

    def commit(self):
        self.commits += 1


def test_sql_deals_mapping_is_validated_and_security_is_not_guessed(tmp_path):
    config, _ = runtime(tmp_path)
    columns = ["id", "time", "security", "price", "qty", "turnover", "jumbo"]
    rows = [(1, datetime(2026, 10, 29, 11), "00662577", 100, 10, 1000, 0)]
    connection = Connection(columns, rows)
    data = read_source(connection, config, "deals", datetime(2026, 10, 29), datetime(2026, 10, 30))
    assert data.iloc[0]["security_key"] == "00662577"
    assert data.iloc[0]["created_at"] == pd.Timestamp("2026-10-29 11:00")
    sql, params = connection.calls[0]
    assert "<%s" in sql and "LIMIT %s" in sql
    assert params[0] == "00662577" and params[-1] == config.raw["max_source_rows"] + 1
    connection.rows = [(1, datetime(2026, 10, 29, 11), "00662578", 100, 10, 1000, 0)]
    with pytest.raises(ValueError, match="different security"):
        read_source(connection, config, "deals", datetime(2026, 10, 29), datetime(2026, 10, 30))


def test_sql_row_limit_never_silently_truncates(tmp_path):
    config, _ = runtime(tmp_path)
    config.raw["max_source_rows"] = 1
    connection = Connection(["id"], [(1,), (2,)])
    with pytest.raises(ValueError, match="nothing was truncated"):
        read_source(connection, config, "deals", datetime(2026, 10, 29), datetime(2026, 10, 30))


def test_schema_is_a_plan_until_explicitly_applied(tmp_path):
    config, _ = runtime(tmp_path)
    connection = Connection()
    statements = schema_plan(connection, config)
    assert len(statements) == 3
    assert any("Y_hat_at_p_t_plus_2" in statement for statement in statements)
    assert any("event_snapshot_json" in statement for statement in statements)
    assert not any(sql.startswith(("CREATE", "ALTER", "INSERT", "UPDATE")) for sql, _ in connection.calls)
    assert connection.commits == 0


def test_event_insert_keeps_sql_nulls_and_identity(tmp_path):
    config, _ = runtime(tmp_path)
    connection = Connection()
    repository = RuntimeRepository(connection, config)
    event = {"target_date": pd.Timestamp("2026-10-29"), "event_id": 1000660, "event_start": pd.Timestamp("2026-10-29 11:00"), "event_confirm_time": pd.NaT, "event_status": "PRELIMINARY", "diff1": float("nan"), "vwap_slope1": -1., "Stage_time_B": 2., "dummy_A": 0}
    with repository.transaction():
        revision, changed, features = repository.save_event(event, datetime(2026, 10, 29, 11, 0, 15), "test")
    assert revision == 1 and changed and features["diff1"] is None
    sql, params = next((sql, params) for sql, params in connection.calls if sql.startswith("INSERT"))
    assert "ON DUPLICATE KEY UPDATE" in sql
    assert params[0] == pd.Timestamp("2026-10-29").date()
    assert not any(value is pd.NaT for value in params)
    assert "00662577" in params and None in params
    assert connection.commits == 1


def test_label_update_does_not_overwrite_features(tmp_path):
    config, _ = runtime(tmp_path)
    connection = Connection()
    repository = RuntimeRepository(connection, config)
    row = {"Y": 2, "Y_hat": 2, "target": -2, "requested": datetime(2026, 10, 29, 11, 2), "actual": datetime(2026, 10, 29, 11, 2), "status": "COMPLETE", "target_date": datetime(2026, 10, 29).date(), "event_id": 1}
    with repository.transaction():
        repository.update_labels([row], datetime(2026, 10, 29, 18))
    sql, params = next((sql, params) for sql, params in connection.calls if sql.startswith("UPDATE"))
    assert "Y_hat_at_p_t_plus_2=%s" in sql
    assert "diff1" not in sql and "Stage_time_B" not in sql
    assert params[3] == -2


def test_repository_rolls_back_failed_batch(tmp_path):
    config, _ = runtime(tmp_path)
    connection = Connection()
    with pytest.raises(ValueError):
        with RuntimeRepository(connection, config).transaction():
            raise ValueError("test")
    assert connection.commits == 0 and connection.rollbacks >= 1


def test_future_rows_do_not_change_available_prefix(tmp_path):
    from production.realtime.processor import snapshot_minutes
    config, path = runtime(tmp_path)
    settings = yaml.safe_load(path.read_text())
    reader = CsvDataReader(Path(settings["paths"]["books"]), Path(settings["paths"]["deals"]))
    books, deals = reader.read_books(config.security), reader.read_deals(config.security)
    cutoff = pd.Timestamp("2026-01-08 12:15:30")
    try:
        first = snapshot_minutes(books, deals, config, cutoff)
    except ValueError as exc:
        if "Insufficient eligible Book history" not in str(exc):
            raise
        pytest.fail("Fixture should have sufficient three-day history")
    books.loc[books["created_at"].gt(cutoff), "total_volume"] = 999999999
    deals.loc[deals["created_at"].gt(cutoff), "price"] = 999999999
    second = snapshot_minutes(books, deals, config, cutoff)
    pd.testing.assert_frame_equal(first, second, check_exact=True)

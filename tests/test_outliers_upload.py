"""Independent conversion and transaction checks, without requiring a database."""
from datetime import date, datetime
from pathlib import Path

import pytest

from production.mysql_connection import MySQLSettings, load_mysql_settings, quote_identifier
from tests.reference_engine.outliers_upload import Column, compare_rows, convert_value, prepare_rows, read_upload_csv, upload_rows

SETTINGS = MySQLSettings(host="localhost", user="test", database="bulldog", table="momentum_outliers", batch_size=1)
SCHEMA = [
    Column("security_key", "varchar", False, max_length=64),
    Column("target_date", "date", False),
    Column("event_id", "bigint", False),
    Column("event_start", "datetime", False, datetime_precision=3),
    Column("diff1", "double", True),
    Column("vol_outlier_or", "tinyint", True, "tinyint(1)"),
    Column("Y_agg", "smallint", True),
]
COLUMNS = [column.name for column in SCHEMA]


def raw(event_id="1.0"):
    return dict(zip(COLUMNS, ["00662577", "2026-01-05", event_id, "2026-01-05 10:30:00.123", "-1.25", "True", ""]))


class FakeConnection:
    def __init__(self, existing=(), fail_insert=False, unique=True, engine="InnoDB"):
        self.rows = list(existing)
        self.pending = []
        self.executed = []
        self.commits = 0
        self.rollbacks = 0
        self.fail_insert = fail_insert
        self.unique = unique
        self.engine = engine
        self.lifecycle = []

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.rows.extend(self.pending)
        self.pending.clear()
        self.commits += 1
        self.lifecycle.append("COMMIT")

    def rollback(self):
        self.pending.clear()
        self.rollbacks += 1
        self.lifecycle.append("ROLLBACK")


class FakeCursor:
    def __init__(self, connection):
        self.connection = connection
        self.result = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def execute(self, sql, params=()):
        self.connection.executed.append((sql, params))
        self.connection.lifecycle.append(sql)
        if "information_schema.TABLES" in sql:
            self.result = [(self.connection.engine,)]
        elif "information_schema.COLUMNS" in sql:
            self.result = [(c.name, c.data_type, "YES" if c.nullable else "NO", c.column_type, c.max_length, c.datetime_precision, None, "") for c in SCHEMA]
        elif "information_schema.STATISTICS" in sql:
            self.result = [("event_key", c, None) for c in COLUMNS[:3]] if self.connection.unique else []
        elif "information_schema.TRIGGERS" in sql:
            self.result = [(0,)]
        elif "GET_LOCK" in sql or "RELEASE_LOCK" in sql:
            self.result = [(1,)]
        elif sql.endswith("FOR UPDATE"):
            self.result = self.connection.rows + self.connection.pending
        elif sql.startswith("SELECT "):
            keys = {tuple(params[i:i + 3]) for i in range(0, len(params), 3)}
            self.result = [row for row in self.connection.rows + self.connection.pending if row[:3] in keys]
        else:
            self.result = []

    def executemany(self, sql, rows):
        self.connection.executed.append((sql, rows))
        if self.connection.fail_insert:
            raise RuntimeError("Simulated insert failure")
        self.connection.pending.extend(rows)

    def fetchone(self):
        return self.result[0] if self.result else None

    def fetchall(self):
        return self.result


def test_expected_conversion_and_null():
    row = prepare_rows(COLUMNS, [raw()], SCHEMA)[0]
    assert row == ("00662577", date(2026, 1, 5), 1, datetime(2026, 1, 5, 10, 30, 0, 123000), -1.25, 1, None)


@pytest.mark.parametrize("value,column", [
    ("1.5", Column("id", "bigint", False)),
    (str(2 ** 63), Column("id", "bigint", False)),
    ("2", Column("flag", "tinyint", False, "tinyint(1)")),
    ("NaN", Column("value", "double", True)),
    ("inf", Column("value", "double", True)),
    ("", Column("value", "double", False)),
    ("abcd", Column("text", "varchar", True, max_length=3)),
    ("2026-01-05 10:30:00.1234", Column("time", "datetime", False, datetime_precision=3)),
    ("2026-01-05T10:30:00+02:00", Column("time", "datetime", False, datetime_precision=3)),
])
def test_invalid_values_are_not_silently_changed(value, column):
    with pytest.raises(ValueError):
        convert_value(value, column)


def test_duplicate_csv_identity_and_date_mismatch_fail():
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_rows(COLUMNS, [raw(), raw("1")], SCHEMA)
    changed = raw()
    changed["target_date"] = "2026-01-06"
    with pytest.raises(ValueError, match="date disagrees"):
        prepare_rows(COLUMNS, [changed], SCHEMA)


def test_missing_target_column_is_not_discarded():
    with pytest.raises(ValueError, match="absent from SQL"):
        prepare_rows(COLUMNS, [raw()], SCHEMA[:-1])


def test_csv_injects_security_only_in_memory(tmp_path):
    source = tmp_path / "outliers.csv"
    source.write_text("target_date,event_id,event_start\n2026-01-05,1.0,2026-01-05 10:30:00\n", encoding="utf-8")
    before = source.read_bytes()
    columns, rows, injected = read_upload_csv(source, "00662577")
    assert columns[0] == "security_key" and rows[0]["security_key"] == "00662577" and injected
    assert source.read_bytes() == before


def test_csv_rejects_wrong_security_and_unknown_columns(tmp_path):
    source = tmp_path / "outliers.csv"
    source.write_text("security_key,target_date,event_id,event_start\n00662578,2026-01-05,1,2026-01-05 10:30:00\n")
    with pytest.raises(ValueError, match="security mismatch"):
        read_upload_csv(source, "00662577")
    source.write_text("target_date,event_id,event_start,secret\n2026-01-05,1,2026-01-05 10:30:00,x\n")
    with pytest.raises(ValueError, match="none were discarded"):
        read_upload_csv(source, "00662577")


def test_check_only_is_read_only_and_has_no_insert_or_commit():
    connection = FakeConnection()
    report = upload_rows(connection, SETTINGS, COLUMNS, [raw()])
    assert report["new_rows"] == 1 and report["inserted_rows"] == 0 and report["ready_to_upload"]
    assert connection.executed[0][0] == "START TRANSACTION READ ONLY"
    assert not any(sql.startswith(("INSERT", "UPDATE", "DELETE", "CREATE", "ALTER")) for sql, _ in connection.executed)
    assert connection.commits == 0 and connection.rollbacks == 1 and connection.rows == []


def test_commit_and_repeat_skip_exactly_equal_rows():
    connection = FakeConnection()
    first = upload_rows(connection, SETTINGS, COLUMNS, [raw(), raw("2")], commit=True)
    second = upload_rows(connection, SETTINGS, COLUMNS, [raw(), raw("2")], commit=True)
    assert first["inserted_rows"] == 2
    assert second["inserted_rows"] == 0 and second["identical_rows"] == 2
    assert len(connection.rows) == 2


def test_conflicts_prevent_all_writes_and_are_reported():
    previous = list(prepare_rows(COLUMNS, [raw()], SCHEMA)[0])
    previous[4] = -9.0
    connection = FakeConnection([tuple(previous)])
    report = upload_rows(connection, SETTINGS, COLUMNS, [raw(), raw("2")])
    assert report["conflict_rows"] == 1 and report["conflicts"][0]["columns"] == ["diff1"]
    with pytest.raises(ValueError, match="blocked"):
        upload_rows(connection, SETTINGS, COLUMNS, [raw(), raw("2")], commit=True)
    assert connection.commits == 0 and len(connection.rows) == 1


def test_nontransactional_table_can_be_checked_but_not_written():
    connection = FakeConnection(engine="MyISAM")
    report = upload_rows(connection, SETTINGS, COLUMNS, [raw()])
    assert not report["ready_to_upload"] and report["write_blockers"]
    with pytest.raises(ValueError, match="blocked"):
        upload_rows(connection, SETTINGS, COLUMNS, [raw()], commit=True)
    assert connection.rows == []


def test_no_unique_key_uses_repeatable_read_locking_scan_and_skips_repeat():
    connection = FakeConnection(unique=False)
    report = upload_rows(connection, SETTINGS, COLUMNS, [raw()])
    assert report["ready_to_upload"] and report["concurrency_control"] == "INNODB_RANGE_LOCKS"
    assert not any(sql.endswith("FOR UPDATE") for sql, _ in connection.executed)
    first = upload_rows(connection, SETTINGS, COLUMNS, [raw()], commit=True)
    second = upload_rows(connection, SETTINGS, COLUMNS, [raw()], commit=True)
    assert first["inserted_rows"] == 1 and second["identical_rows"] == 1
    assert len(connection.rows) == 1
    lifecycle = connection.lifecycle
    start = next(i for i, sql in enumerate(lifecycle) if sql.endswith("FOR UPDATE"))
    assert lifecycle.index("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ") < start
    assert lifecycle.index("START TRANSACTION") < start < lifecycle.index("COMMIT")
    assert not any(sql.startswith(("LOCK TABLES", "UNLOCK TABLES", "ALTER", "CREATE")) for sql in lifecycle)


def test_locking_scan_rolls_back_on_failure():
    connection = FakeConnection(unique=False, fail_insert=True)
    with pytest.raises(RuntimeError, match="Simulated"):
        upload_rows(connection, SETTINGS, COLUMNS, [raw()], commit=True)
    assert "ROLLBACK" in connection.lifecycle
    assert connection.commits == 0 and connection.rows == []


def test_conflict_with_no_unique_key_never_writes_and_rolls_back():
    previous = list(prepare_rows(COLUMNS, [raw()], SCHEMA)[0])
    previous[4] = -9.0
    connection = FakeConnection([tuple(previous)], unique=False)
    with pytest.raises(ValueError, match="conflicting existing"):
        upload_rows(connection, SETTINGS, COLUMNS, [raw()], commit=True)
    assert len(connection.rows) == 1 and connection.commits == 0
    assert "ROLLBACK" in connection.lifecycle


def test_refused_locking_read_does_not_attempt_insert(monkeypatch):
    connection = FakeConnection(unique=False)
    original = FakeCursor.execute
    def refuse(self, sql, params=()):
        if sql.endswith("FOR UPDATE"):
            raise RuntimeError("Locking read privilege missing")
        return original(self, sql, params)
    monkeypatch.setattr(FakeCursor, "execute", refuse)
    with pytest.raises(RuntimeError, match="privilege missing"):
        upload_rows(connection, SETTINGS, COLUMNS, [raw()], commit=True)
    assert connection.rows == [] and connection.commits == 0


def test_insert_failure_rolls_back_without_commit():
    connection = FakeConnection(fail_insert=True)
    with pytest.raises(RuntimeError, match="Simulated"):
        upload_rows(connection, SETTINGS, COLUMNS, [raw()], commit=True)
    assert connection.commits == 0 and connection.rollbacks == 1 and connection.rows == []


def test_changed_source_before_commit_rolls_back_staged_rows():
    connection = FakeConnection()
    def fail():
        raise RuntimeError("CSV changed")
    with pytest.raises(RuntimeError, match="CSV changed"):
        upload_rows(connection, SETTINGS, COLUMNS, [raw()], commit=True, before_commit=fail)
    assert connection.commits == 0 and connection.rows == [] and connection.pending == []


def test_missing_rows_are_detected_on_readback(monkeypatch):
    connection = FakeConnection()
    import tests.reference_engine.outliers_upload as module
    monkeypatch.setattr(module, "existing_rows", lambda *args, **kwargs: {})
    with pytest.raises(RuntimeError, match="read-back"):
        upload_rows(connection, SETTINGS, COLUMNS, [raw()], commit=True)
    assert connection.commits == 0 and connection.rows == []


def test_identifiers_and_credentials_are_validated(tmp_path):
    with pytest.raises(ValueError):
        quote_identifier("table` DROP")
    source = tmp_path / "mysql.yaml"
    source.write_text("host: localhost\npassword: do-not-store\n")
    with pytest.raises(ValueError, match="environment"):
        load_mysql_settings(source)


def test_compare_rows_preserves_real_zero_and_null_difference():
    columns = ["security_key", "target_date", "event_id", "Y_agg"]
    row = ("00662577", date(2026, 1, 5), 1, None)
    new, identical, conflicts = compare_rows(columns, [row], {row[:3]: row[:3] + (0,)})
    assert new == [] and identical == 0 and conflicts[0]["columns"] == ["Y_agg"]


def test_requested_reference_csv_has_expected_scope():
    source = Path(__file__).resolve().parents[1] / "data/reference/historical/outliers00662577.csv"
    columns, rows, injected = read_upload_csv(source, "00662577")
    assert len(columns) == 71 and len(rows) == 1065 and injected

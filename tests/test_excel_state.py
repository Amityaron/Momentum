"""Excel persistence, restart and SQL/Excel commit recovery using a local SQL database."""
from datetime import datetime

import pytest
from openpyxl import load_workbook

from production.database.repositories import RuntimeRepository
from production.excel_state import ExcelState
from test_state_events import repository as sql_repository, event


@pytest.fixture
def repository(sql_repository, tmp_path):
    result = sql_repository
    result.connection.database.execute("DROP TABLE state")
    result.config.raw.update(state_backend="excel", state_file=str(tmp_path / "00662577.xlsx"))
    result.excel = ExcelState(result.config.raw["state_file"], result.config.security, result.connection)
    return result


def test_excel_event_state_survives_restart_without_sql_state_table(repository):
    now = datetime(2026, 11, 5, 12)
    with repository.transaction():
        repository.save_event(event(), now, "test")
    workbook = load_workbook(repository.excel.path)
    assert workbook["Overview"]["B3"].value == "00662577"
    assert workbook["Events"]["B2"].value == 1000660
    workbook.close()
    restarted = RuntimeRepository(repository.connection, repository.config)
    restarted._outlier_columns = repository._outlier_columns
    with restarted.transaction():
        assert restarted.save_event(event(), now, "test")[:2] == (1, False)
    assert restarted.get_state("event:2026-11-05:1000660")["event_revision"] == 1
    assert not any("FROM state" in sql or "INTO state" in sql for sql in repository.connection.calls)


def test_long_json_and_null_values_roundtrip_without_excel_cell_truncation(repository):
    value = {"details": "x" * 70000, "missing": None, "zero": 0}
    with repository.transaction():
        repository.put_state("last_training", value, datetime(2026, 11, 5, 12))
    assert repository.get_state("last_training") == value
    workbook = load_workbook(repository.excel.path)
    assert workbook["State"].max_row == 4
    workbook.close()


def test_rollback_does_not_publish_excel_changes(repository):
    with pytest.raises(ValueError):
        with repository.transaction():
            repository.save_event(event(), datetime(2026, 11, 5, 12), "test")
            raise ValueError("rollback")
    assert repository.get_state("event:2026-11-05:1000660") is None
    assert not repository.excel.path.exists()
    assert not repository.excel.journal.exists()


def test_recovery_promotes_excel_after_sql_commit_before_file_replacement(repository, monkeypatch):
    def fail():
        raise PermissionError("Simulated locked workbook")
    monkeypatch.setattr(repository.excel, "commit", fail)
    with pytest.raises(PermissionError):
        with repository.transaction():
            repository.save_event(event(), datetime(2026, 11, 5, 12), "test")
    assert repository.excel.journal.exists()
    assert repository.connection.database.execute("SELECT COUNT(*) FROM outliers").fetchone()[0] == 1
    assert repository.get_state("event:2026-11-05:1000660")["event_revision"] == 1
    assert repository.excel.path.exists() and not repository.excel.journal.exists()


def test_recovery_discards_prepared_excel_when_sql_commit_failed(repository, monkeypatch):
    def fail():
        raise RuntimeError("Simulated SQL commit failure")
    monkeypatch.setattr(repository.connection, "commit", fail)
    with pytest.raises(RuntimeError):
        with repository.transaction():
            repository.save_event(event(), datetime(2026, 11, 5, 12), "test")
    assert repository.excel.journal.exists()
    assert repository.get_state("event:2026-11-05:1000660") is None
    assert not repository.excel.path.exists() and not repository.excel.journal.exists()


def test_nightly_labels_feed_training_from_sql_rows_and_excel_targets(repository):
    from datetime import date
    from production.services.training import training_events
    source = event()
    source.update(vwap_slope1=-1.0, Stage_time_B=10., dummy_A=0)
    now = datetime(2026, 11, 5, 18)
    repository.config.raw["min_training_rows"] = 1
    with repository.transaction():
        repository.save_event(source, now, "test")
    with repository.transaction():
        repository.update_labels([{"target_date": date(2026, 11, 5), "event_id": source["event_id"], "Y": -1, "Y_hat": 0, "target": 2, "requested": now, "actual": now, "status": "COMPLETE"}], now)
    rows = repository.events(date(2026, 11, 5), date(2026, 11, 6))
    accepted, rejected = training_events(rows, repository.config)
    assert len(accepted) == 1 and rejected.empty
    assert accepted.iloc[0]["Y_hat"] == 0
    assert accepted.iloc[0]["Y_hat_at_p_t_plus_2"] == 2
    assert accepted.iloc[0]["Stage_time_B"] == 10.

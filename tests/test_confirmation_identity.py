"""Confirmation identity is enforced before Outliers and prediction publication."""
from copy import deepcopy
from datetime import date, datetime

import pandas as pd
import pytest

from test_sql_prediction_jobs import live, runtime_config
from test_live_once_per_event import event
from production.database.event_identity import DuplicateConfirmation
from production.database.live_repository import LiveRepository
from production.realtime.live_events import TRACKING_SLOT, select_live_events
from trading.job_cycle import dispatch_sql_events
from training.day_repair import persist_repaired_day

NOW = datetime(2026, 11, 5, 11, 2)


def save(source, value):
    with source.transaction():
        return source.save_event(value, NOW, "confirmation_test")


def test_first_persisted_wins_even_with_a_larger_id(live):
    first = dict(event(live.original), event_id=1000777)
    save(live.source, first)
    later = dict(first, event_id=1000660)
    with pytest.raises(DuplicateConfirmation) as caught:
        save(live.source, later)
    assert caught.value.owner_id == 1000777
    assert live.connection.database.execute("SELECT event_id FROM outliers").fetchall() == [(1000777,)]


def test_same_event_can_be_updated(live):
    first = event(live.original)
    save(live.source, first)
    save(live.source, dict(first, diff1=-17.0))
    assert live.connection.database.execute("SELECT event_id,diff1 FROM outliers").fetchall() == [(first["event_id"], -17.0)]


@pytest.mark.parametrize("confirmation", [None, pd.NaT, pd.Timestamp("2026-11-05 11:01:00.001"), pd.Timestamp("2026-11-06 11:01")])
def test_distinct_or_missing_confirmation_is_not_suppressed(live, confirmation):
    first = event(live.original)
    save(live.source, first)
    save(live.source, dict(first, event_id=1000661, event_confirm_time=confirmation))
    assert live.connection.database.execute("SELECT COUNT(*) FROM outliers").fetchone()[0] == 2


def test_same_confirmation_for_another_security_is_allowed(live):
    first = event(live.original)
    save(live.source, first)
    other = deepcopy(live.original)
    other.security = "00585018"
    repository = LiveRepository(live.connection, other, {})
    repository._outlier_columns = live.source._outlier_columns
    save(repository, first)
    assert live.connection.database.execute("SELECT COUNT(*) FROM outliers").fetchone()[0] == 2


def test_sql_guard_survives_loss_of_ram(live):
    first = event(live.original)
    save(live.source, first)
    restarted = LiveRepository(live.connection, live.original, {})
    restarted._outlier_columns = live.source._outlier_columns
    with pytest.raises(DuplicateConfirmation):
        save(restarted, dict(first, event_id=1000661))


def test_one_confirmation_produces_one_forecast_per_model(live):
    first = event(live.original)
    second = dict(first, event_id=1000662, event_volume_time=pd.Timestamp("2026-11-05 11:02"))
    def run(now):
        return dispatch_sql_events(live.source, live.original, [live.original, live.star],
            live.repositories, live.ready, live.jobs, pd.DataFrame(), [first, second], now,
            "sql-session", lambda *args: pytest.fail("Unexpected publication failure"))
    result = run(NOW)
    assert result["duplicate_confirmation_events"] == 1
    assert result["events"] == result["newly_confirmed_events"] == 1
    assert live.connection.database.execute("SELECT event_id FROM outliers").fetchall() == [(first["event_id"],)]
    assert live.connection.database.execute("SELECT event_id,no_2_minutes FROM predictions").fetchall() == [(first["event_id"], 1)]
    assert live.connection.database.execute("SELECT event_id,status FROM jobs").fetchall() == [(first["event_id"], "PENDING")]
    run(datetime(2026, 11, 5, 11, 3))
    assert live.connection.database.execute("SELECT event_id,no_2_minutes FROM predictions ORDER BY no_2_minutes").fetchall() == [(first["event_id"], 0), (first["event_id"], 1)]
    assert run(datetime(2026, 11, 5, 11, 4))["duplicate_confirmation_events"] == 0


def test_repair_skips_duplicate_and_labels_only_retained_rows(live):
    first = event(live.original)
    duplicate = dict(first, event_id=1000662)
    labels = [dict(target_date=date(2026, 11, 5), event_id=row["event_id"], Y=2, Y_hat=2,
                   target=-2, requested=NOW, actual=NOW, status="COMPLETE") for row in [first, duplicate]]
    result = persist_repaired_day(live.source, live.original, date(2026, 11, 5),
                                  [first, duplicate], labels, pd.DataFrame(), NOW)
    assert result["confirmed_events"] == result["labelled_events"] == 1
    assert result["duplicate_confirmation_events"] == 1
    assert live.connection.database.execute("SELECT event_id,Y_agg,Y_hat FROM outliers").fetchall() == [(first["event_id"], 2, 2)]
    assert live.connection.database.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0


def test_existing_duplicates_are_preserved_and_remain_updateable(live):
    first = event(live.original)
    save(live.source, first)
    live.connection.database.execute("INSERT INTO outliers (security_key,target_date,event_id,event_confirm_time) SELECT security_key,target_date,1000662,event_confirm_time FROM outliers")
    live.connection.commit()
    save(live.source, dict(first, event_id=1000662, diff1=-19.0))
    assert live.connection.database.execute("SELECT COUNT(*) FROM outliers").fetchone()[0] == 2
    assert live.connection.database.execute("SELECT diff1 FROM outliers WHERE event_id=1000662").fetchone()[0] == -19.0


def test_bootstrap_skips_duplicate_in_sql_labels_and_export(live, tmp_path, monkeypatch):
    from types import SimpleNamespace
    import training.bootstrap as module
    import training.coverage as coverage_module
    first = event(live.original)
    second = dict(first, event_id=1000662)
    events = pd.DataFrame([first, second])
    minutes = pd.DataFrame({"Y": [2]}, index=pd.to_datetime(["2026-11-05 11:00"]))
    coverage = pd.DataFrame({"date": ["2026-11-05"]})
    stock = live.original
    stock.warmup_days = 0
    stock.training_window = lambda: (date(2026, 11, 5), date(2026, 11, 6))
    monkeypatch.setattr(module, "HistoryReader", lambda *args: SimpleNamespace(read=lambda *args: ({}, coverage, [])))
    monkeypatch.setattr(module, "validate_coverage", lambda *args: coverage.iloc[:0])
    monkeypatch.setattr(module, "calculate_history", lambda *args, **kwargs: (minutes, events, pd.DataFrame(), pd.DataFrame()))
    monkeypatch.setattr(module, "preparation_signature", lambda *args: "test")
    monkeypatch.setattr(coverage_module, "save_coverage_report", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "attach_targets", lambda *args: [dict(target_date=date(2026, 11, 5),
        event_id=row["event_id"], Y=2, Y_hat=2, target=2, requested=NOW, actual=NOW, status="COMPLETE")
        for row in [first, second]])
    result = module.bootstrap(live.source, stock, tmp_path, NOW, lambda *args, **kwargs: None)
    assert result["events"] == 1 and result["generated_events"] == 2
    assert result["duplicate_confirmation_events"] == 1
    assert pd.read_csv(tmp_path / "outliers.csv")["event_id"].tolist() == [first["event_id"]]
    assert live.connection.database.execute("SELECT event_id,Y_agg FROM outliers").fetchall() == [(first["event_id"], 2)]

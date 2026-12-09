"""Approved training inclusion preserves event status and SQL prediction rows."""
from datetime import date, datetime
from types import SimpleNamespace
import pandas as pd
from test_state_events import repository, event
from production.services.training import training_events
from training.excluded_labels import include_labelled_events


def test_approved_labels_preserve_cancelled_audit_and_prediction(repository):
    now = datetime(2026, 11, 5, 18)
    source = dict(event(), event_status="CANCELLED")
    with repository.transaction():
        repository.save_event(source, now, "original")
        repository.connection.database.execute("INSERT INTO predictions (security_key,target_date,event_id,status) VALUES ('00662577','2026-11-05',1000660,'ACTIVE')")
    before = repository.connection.database.execute("SELECT * FROM predictions").fetchall()
    label = dict(target_date=date(2026,11,5), event_id=1000660, Y=-1, Y_hat=0,
                 target=2, requested=now, actual=now, status="COMPLETE")
    include_labelled_events(repository, [label], now)
    row = repository.events(date(2026,11,5), date(2026,11,6)).iloc[0]
    assert row["Y_agg"] == -1 and row["Y_hat"] == 0
    assert row["Y_hat_at_p_t_plus_2"] == 2 and row["event_status"] == "CANCELLED"
    assert row["training_include_cancelled"] == True and row["diff1"] == -3
    assert repository.connection.database.execute("SELECT * FROM predictions").fetchall() == before


def test_only_explicitly_approved_cancelled_rows_enter_training(repository):
    base = dict(security_key=repository.config.security, target_date="2026-11-05",
                event_start="2026-11-05 11:00", Y_hat_at_p_t_plus_2=2,
                diff1=-3, vwap_slope1=-1, Stage_time_B=10, dummy_A=0)
    frame = pd.DataFrame([
        dict(base,event_id=1,event_status="CANCELLED",training_include_cancelled=True),
        dict(base,event_id=2,event_status="CANCELLED",training_include_cancelled=False),
        dict(base,event_id=3,event_status="CANCELLED"),
        dict(base,event_id=4,event_status="HISTORICAL"),
    ])
    config = SimpleNamespace(rf=repository.config.rf,security=repository.config.security,
                             raw={"min_training_rows":1})
    accepted, rejected = training_events(frame, config)
    assert accepted["event_id"].tolist() == [1,4]
    assert rejected.empty

"""SQL daily mode reads saved events and one day's Deals, never annual Books."""
from datetime import date,datetime
from pathlib import Path
import pandas as pd
import pytest
from test_training_session import session_system, prepare_runner
from test_state_events import repository, event
from training.sql_daily import complete_sql_labels


def test_sql_mode_never_checks_or_rebuilds_annual_preparation(monkeypatch,session_system):
    runner,stock,log,events,locks,days,activation=prepare_runner(monkeypatch,session_system)
    stock.training.update(mode="sql",allow_during_market=True)
    stock.eligible_training_dates=[]
    monkeypatch.setattr(runner,"bootstrap",lambda *args:pytest.fail("SQL mode must not bootstrap"))
    monkeypatch.setattr(runner,"preparation_signature",lambda *args:pytest.fail("SQL mode must not require a source preparation signature"))
    def label(*args):
        events.append("SQL_LABELS_CALLED")
        return [dict(date="2026-11-06",events=1,labelled=1,missing_targets=0)]
    monkeypatch.setattr(runner,"complete_sql_labels",label)
    def train(*args,**kwargs):
        assert "SQL_LABELS_CALLED" in events
        assert not hasattr(stock,"eligible_training_dates")
        return dict(model_path="verified-model.joblib",model_id="verified")
    monkeypatch.setattr(runner,"train_from_sql",train)
    result=runner.run_stock(session_system,stock,log)
    assert result["status"]=="MODEL_PUBLISHED" and result["training_mode"]=="sql"
    assert not days and activation==["verified-model.joblib"]


def test_sql_check_does_not_load_annual_sources(monkeypatch,session_system):
    runner,stock,log,events,locks,days,activation=prepare_runner(monkeypatch,session_system)
    stock.training["mode"]="sql"
    monkeypatch.setattr(runner,"sql_event_check",lambda *args:dict(status="SQL_OUTLIERS_CHECKED",sql_event_rows=12,sql_writes=0))
    result=runner.run_stock(session_system,stock,log,check=True)
    assert result["sql_writes"]==0 and result["sql_event_rows"]==12
    assert not locks and not days and not activation


def test_one_day_y_is_written_to_existing_rows_without_predictions(repository,monkeypatch,tmp_path):
    import training.sql_daily as module
    day=date(2026,11,5)
    config=repository.config
    config.training_window=lambda:(date(2025,11,8),date(2026,11,6))
    config.label_days=lambda now:[day]
    config.training={}
    with repository.transaction():
        repository.save_event(dict(event(),event_status="CONFIRMED"),datetime(2026,11,5,18),"live")
    source_calls=[]
    def read(connection,stock,kind,start,end):
        source_calls.append((kind,start.date(),end.date()))
        return pd.DataFrame({"source_id_key":["1"]})
    monkeypatch.setattr(module,"read_source",read)
    minutes=pd.DataFrame({"Y":[-1,-1,2],"price_1m":[100,101,102]},index=pd.to_datetime(["2026-11-05 11:00","2026-11-05 11:01","2026-11-05 11:02"]))
    monkeypatch.setattr("production.services.labels.label_deals",lambda *args:minutes)
    result=complete_sql_labels(repository,config,datetime(2026,11,6,18),tmp_path,lambda *args,**kwargs:None)
    row=repository.events(day,date(2026,11,6)).iloc[0]
    assert row["Y_agg"]==-1 and row["Y_hat"]==0 and row["Y_hat_at_p_t_plus_2"]==2
    assert row["diff1"]==-3 and source_calls==[("deals",day,date(2026,11,6))]
    assert result[0]["missing_Y_agg"]==0 and result[0]["missing_Y_hat"]==0
    assert repository.connection.database.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]==0
    assert (tmp_path/"2026-11-05"/"before.json").is_file()


def test_label_date_outside_training_window_is_blocked(repository,tmp_path):
    config=repository.config
    config.training_window=lambda:(date(2025,1,1),date(2026,1,1))
    config.label_days=lambda now:[date(2026,11,11)]
    config.training={"override_label_start":"2026-11-11"}
    with pytest.raises(ValueError,match="outside the SQL training window"):
        complete_sql_labels(repository,config,datetime(2026,11,12),tmp_path,lambda *args,**kwargs:None)


def test_sql_labels_honor_configured_end_instead_of_a_newer_closed_day():
    from types import SimpleNamespace
    from training.sql_daily import sql_label_days
    stock=SimpleNamespace(training={},label_days=lambda now:[date(2026,11,12)],
        training_window=lambda:(date(2025,11,8),date(2026,11,12)),
        can_close=lambda day,now:day<=date(2026,11,11))
    assert sql_label_days(stock,datetime(2026,11,12,19))==[date(2026,11,11)]


def test_sql_labels_find_last_trading_day_when_window_ends_on_weekend():
    from types import SimpleNamespace
    from training.sql_daily import sql_label_days
    stock=SimpleNamespace(training={},label_days=lambda now:[date(2026,11,9)],
        training_window=lambda:(date(2025,11,8),date(2026,11,8)),
        can_close=lambda day,now:day.weekday() in [0,1,2,3,4])
    assert sql_label_days(stock,datetime(2026,11,9,19))==[date(2026,11,6)]

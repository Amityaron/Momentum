"""Market-hours opt-in, closed-date labels and independent trainer locks."""
from contextlib import contextmanager
from copy import deepcopy
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from momentum_common.config import SystemConfig
from training.policy import check_training_session, training_locks

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def session_system(tmp_path):
    raw = yaml.safe_load((ROOT / "config/system.yaml").read_text(encoding="utf-8"))
    raw["root"] = str(ROOT)
    raw["securities"] = [deepcopy(raw["securities"][0])]
    training = raw["securities"][0]["training"]
    training.pop("start_date", None)
    training.pop("end_date", None)
    training["calendar_year"] = 2025
    training["mode"] = "auto"
    training["allow_during_market"] = False
    raw["paths"] = {key:str(tmp_path/key) for key in raw["paths"]}
    path = tmp_path / "system.yaml"
    path.write_text(yaml.safe_dump(raw),encoding="utf-8")
    return SystemConfig(path)


def test_missing_permission_defaults_to_false(session_system):
    raw = deepcopy(session_system.raw)
    del raw["securities"][0]["training"]["allow_during_market"]
    session_system.path.write_text(yaml.safe_dump(raw))
    stock = SystemConfig(session_system.path).enabled()[0]
    assert stock.training["allow_during_market"] is False
    with pytest.raises(ValueError,match="allow_during_market"):
        check_training_session(stock,datetime(2026,11,9,12))


@pytest.mark.parametrize("value",["true",1,None])
def test_permission_requires_a_yaml_boolean(session_system,value):
    raw = deepcopy(session_system.raw)
    raw["securities"][0]["training"]["allow_during_market"] = value
    session_system.path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError,match="allow_during_market must be true or false"):
        SystemConfig(session_system.path)


@pytest.mark.parametrize("allowed,market,expected",[(False,False,False),(True,False,False),(True,True,True)])
def test_session_policy_explicit_cases(allowed,market,expected):
    stock = SimpleNamespace(training={"allow_during_market":allowed},during_market=lambda now:market)
    assert check_training_session(stock,datetime(2026,11,9,12)) is expected


@pytest.mark.parametrize("allowed,expected",[(False,["training_run","live"]),(True,["training_run"])])
def test_training_is_serialized_and_opt_in_keeps_live_lock_available(allowed,expected):
    entered,released = [],[]
    class Repository:
        @contextmanager
        def lock(self,purpose):
            entered.append(purpose)
            try:
                yield
            finally:
                released.append(purpose)
    with training_locks(Repository(),SimpleNamespace(training={"allow_during_market":allowed})):
        assert entered == expected
    assert released == expected[::-1]


def prepare_runner(monkeypatch,session_system):
    import training.runner as runner
    stock = session_system.enabled()[0]
    stock.now = lambda:datetime(2026,11,9,12)
    events,locks,days,activation = [],[],[],[]
    class Connection:
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def rollback(self): pass
    class Repository:
        @contextmanager
        def lock(self,purpose):
            locks.append(purpose)
            yield
        def get_state(self,slot):
            return {"preparation_signature":"ready", "calculation_contract":stock.raw["calculation_contract"]}
    class Registry:
        def __init__(self,*args): pass
        def activate(self,path,*args,**kwargs): activation.append(path)
    monkeypatch.setattr(runner,"connect_mysql",lambda config:Connection())
    monkeypatch.setattr(runner,"check_stock",lambda *args,**kwargs:{"security":stock.security})
    monkeypatch.setattr(runner,"RuntimeRepository",lambda *args:Repository())
    monkeypatch.setattr(runner,"preparation_signature",lambda stock:"ready")
    monkeypatch.setattr(runner,"ModelRegistry",Registry)
    def read(connection,stock,kind,start,end):
        days.append(start.date())
        return pd.DataFrame({"source_id_key":["1"]})
    monkeypatch.setattr(runner,"read_source",read)
    monkeypatch.setattr(runner,"complete_day_labels",lambda *args:{"events":1,"labelled":1,"missing_targets":0})
    monkeypatch.setattr(runner,"train_from_sql",lambda *args,**kwargs:{"model_path":"verified-model.joblib","model_id":"test-model"})
    log=SimpleNamespace(run_id="session-test",emit=lambda code,message,**kwargs:events.append(code))
    return runner,stock,log,events,locks,days,activation


def test_enabled_market_training_runs_on_last_closed_date(monkeypatch,session_system):
    runner,stock,log,events,locks,days,activation=prepare_runner(monkeypatch,session_system)
    stock.training["allow_during_market"] = True
    result=runner.run_stock(session_system,stock,log)
    assert result["status"] == "MODEL_PUBLISHED"
    assert days == [date(2026,11,6)]
    assert locks == ["training_run"]
    assert activation == ["verified-model.joblib"]
    assert "TRAINING_DURING_MARKET" in events


def test_default_market_block_prevents_source_reads_and_publication(monkeypatch,session_system):
    runner,stock,log,events,locks,days,activation=prepare_runner(monkeypatch,session_system)
    with pytest.raises(ValueError,match="allow_during_market"):
        runner.run_stock(session_system,stock,log)
    assert not locks and not days and not activation


def test_preflight_remains_allowed_without_market_training_permission(monkeypatch,session_system):
    runner,stock,log,events,locks,days,activation=prepare_runner(monkeypatch,session_system)
    import momentum_common.sources as sources
    class History:
        def __init__(self,*args): pass
        def read(self,*args):
            coverage=pd.DataFrame([dict(date="2025-01-05",expected=True,books=1,deals=1)])
            return {},coverage,[]
    monkeypatch.setattr(sources,"HistoryReader",History)
    result=runner.run_stock(session_system,stock,log,check=True)
    assert result["status"] == "SOURCES_CHECKED"
    assert result["sql_writes"] == 0
    assert not locks and not days and not activation


def test_market_permission_does_not_allow_labeling_an_open_date(session_system):
    stock=session_system.enabled()[0]
    stock.training.update(allow_during_market=True,override_label_start="2026-11-09",override_label_end="2026-11-09")
    now=datetime(2026,11,9,12)
    assert check_training_session(stock,now)
    with pytest.raises(ValueError,match="has not closed"):
        stock.label_days(now)


def test_explicit_window_in_unfinished_year_is_allowed(monkeypatch, session_system):
    runner, stock, log, events, locks, days, activation = prepare_runner(monkeypatch, session_system)
    stock.training.pop("calendar_year")
    stock.training.update(start_date="2025-11-08", end_date="2026-11-08", allow_during_market=True)
    assert runner.run_stock(session_system, stock, log)["status"] == "MODEL_PUBLISHED"


def test_unclosed_explicit_window_is_rejected(monkeypatch, session_system):
    runner, stock, log, events, locks, days, activation = prepare_runner(monkeypatch, session_system)
    stock.training.pop("calendar_year")
    stock.training.update(start_date="2025-11-08", end_date="2026-11-09", allow_during_market=True)
    with pytest.raises(ValueError, match="end date has not closed"):
        runner.run_stock(session_system, stock, log)
    assert not activation


@pytest.mark.parametrize("last,now,allowed", [
    ("2026-11-09", datetime(2026,11,9,17,20), False),
    ("2026-11-09", datetime(2026,11,9,17,34,59), False),
    ("2026-11-09", datetime(2026,11,9,17,35), True),
    ("2026-11-09", datetime(2026,11,9,19), True),
    ("2026-11-06", datetime(2026,11,6,13,39,59), False),
    ("2026-11-06", datetime(2026,11,6,13,40), True),
    ("2026-11-08", datetime(2026,11,9,12), True),
    ("2026-11-10", datetime(2026,11,9,19), False),
    ("2026-11-08", datetime(2026,11,8,12), True),
])
def test_training_window_close_boundaries(session_system, last, now, allowed):
    from training.policy import check_training_window
    stock = session_system.enabled()[0]
    stock.training.pop("calendar_year")
    stock.training.update(start_date="2025-11-08", end_date=last)
    if allowed:
        check_training_window(stock, now)
    else:
        with pytest.raises(ValueError, match="has not closed|ends in the future"):
            check_training_window(stock, now)


def test_current_closed_date_runs_training_and_labels(monkeypatch, session_system):
    runner, stock, log, events, locks, days, activation = prepare_runner(monkeypatch, session_system)
    stock.training.pop("calendar_year")
    stock.training.update(start_date="2025-11-08", end_date="2026-11-09")
    stock.now = lambda: datetime(2026,11,9,17,35)
    result = runner.run_stock(session_system, stock, log)
    assert result["status"] == "MODEL_PUBLISHED"
    assert days == [date(2026,11,9)]
    assert activation == ["verified-model.joblib"]


def test_current_closed_date_allows_preflight(monkeypatch, session_system):
    runner, stock, log, events, locks, days, activation = prepare_runner(monkeypatch, session_system)
    stock.training.pop("calendar_year")
    stock.training.update(start_date="2025-11-08", end_date="2026-11-09")
    stock.now = lambda: datetime(2026,11,9,17,35)
    import momentum_common.sources as sources
    reads = []
    class History:
        def __init__(self,*args): pass
        def read(self,start,end):
            reads.append((start,end))
            return {}, pd.DataFrame([dict(date="2026-11-09",expected=True,books=1,deals=1)]), []
    monkeypatch.setattr(sources,"HistoryReader",History)
    result = runner.run_stock(session_system,stock,log,check=True)
    assert result["status"] == "SOURCES_CHECKED"
    assert reads == [(date(2025,10,18),date(2026,11,10))]
    assert not activation and not days

@pytest.mark.parametrize("now, expected", [
    (datetime(2026, 11, 30, 17, 34, 59), date(2026, 11, 27)),
    (datetime(2026, 11, 30, 17, 35), date(2026, 11, 30)),
])
def test_latest_closed_training_uses_session_delay(session_system, now, expected):
    stock = session_system.enabled()[0]
    stock.training.pop("calendar_year")
    stock.training.update(start_date="2025-11-08", end_date="latest_closed", mode="sql")
    stock.now = lambda: now
    assert stock.resolved_training(now)["end_date"] == expected.isoformat()
    assert stock.label_days(now) == [expected]

"""New project boundaries, source union and multi-stock scheduling contracts."""
from copy import deepcopy
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import threading
import time

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))

from momentum_common.config import SystemConfig
from momentum_common.sources import merge_rows, SnapshotCache, snapshot_identity
from momentum_common.logging import RunLog
from trading.scheduler import Scheduler
from trading.service import StockWorker


@pytest.fixture
def system(tmp_path):
    raw = yaml.safe_load((ROOT / "config/system.yaml").read_text(encoding="utf-8"))
    for item in raw["securities"]:
        item["training"].pop("start_date", None)
        item["training"].pop("end_date", None)
        item["training"]["calendar_year"] = 2025
    raw["root"] = str(ROOT)
    raw["paths"] = {name: str(tmp_path / name) for name in raw["paths"]}
    path = tmp_path / "system.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return SystemConfig(path)


def test_fixed_calendar_year_and_after_midnight(system):
    stock = system.enabled()[0]
    assert stock.training_window(date(2030, 11, 1)) == (date(2025,1,1), date(2026,1,1))
    assert stock.label_days(datetime(2026,11,7,1,0)) == [date(2026,11,6)]
    assert stock.label_days(datetime(2026,11,9,10,0)) == [date(2026,11,6)]
    assert stock.label_days(datetime(2026,11,6,15,16)) == [date(2026,11,6)]


def test_duplicate_normalized_security_rejected(system):
    raw = deepcopy(system.raw)
    duplicate = deepcopy(raw["securities"][0])
    duplicate["security"] = str(int(raw["securities"][0]["security"]))
    raw["securities"].append(duplicate)
    system.path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="Duplicate security"):
        SystemConfig(system.path)


def test_missing_model_is_allowed_in_shared_list(system):
    raw = deepcopy(system.raw)
    raw["securities"][0]["initial_model"] = None
    system.path.write_text(yaml.safe_dump(raw))
    assert SystemConfig(system.path).enabled()[0].raw["initial_model"] is None


def books(ids, times=None, prices=None):
    return pd.DataFrame(dict(source_id_key=ids, id=ids, security_key="00662577",
                             created_at=pd.to_datetime(times or ["2025-06-02 11:00:00"] * len(ids)),
                             total_volume=100, bid_price_1=prices or list(range(len(ids)))))


def test_union_fills_rows_inside_existing_date():
    primary = books(["1"], prices=[50])
    sql = books(["1","2"], prices=[50,51])
    merged, conflicts = merge_rows(primary, sql)
    assert merged.source_id_key.tolist() == ["1","2"]
    assert not conflicts


def test_conflict_retains_csv_and_reports_identity():
    primary, sql = books(["1"], prices=[50]), books(["1"], prices=[51])
    merged, conflicts = merge_rows(primary, sql, reject_conflicts=False)
    assert merged.bid_price_1.tolist() == [50]
    assert conflicts == ["1"]
    with pytest.raises(ValueError, match="SOURCE_CONFLICT"):
        merge_rows(primary,sql)


def test_unrelated_database_ids_use_business_snapshot_identity():
    left = snapshot_identity(books(["42"], prices=[50]))
    right = snapshot_identity(books(["900"], prices=[50]))
    assert left.source_id_key.iloc[0] == right.source_id_key.iloc[0]
    merged, _ = merge_rows(left,right)
    assert len(merged)==1
    assert merged.original_source_id.iloc[0]=="42"


def test_different_depth_updates_with_same_clock_are_preserved():
    frame=snapshot_identity(books(["1","2"],prices=[50,51]))
    assert len(frame)==2
    assert frame.source_id_key.nunique()==2


def test_overlap_cache_replaces_revisions_and_full_refresh_finds_old_late_rows(monkeypatch):
    import momentum_common.sources as sources
    config = SimpleNamespace(overlap_seconds=300, refresh_seconds=900)
    start=datetime(2026,11,1)
    first=datetime(2026,11,6,11,0)
    calls=[]
    tick=[0]
    def read(connection, config, lower, end):
        calls.append(lower)
        if len(calls)==1:
            frame=books(["1","2"], ["2026-11-06 10:00","2026-11-06 10:59"], [50,51])
        elif len(calls)==2:
            frame=books(["2","3"], ["2026-11-06 10:59","2026-11-06 11:00"], [52,53])
        else:
            frame=books(["1","2","3","4"], ["2026-11-06 10:00","2026-11-06 10:59","2026-11-06 11:00","2026-11-06 10:01"], [50,52,53,54])
        return {"books":frame,"deals":frame.copy()}
    monkeypatch.setattr(sources,"read_pair",read)
    monkeypatch.setattr(sources,"monotonic",lambda:tick[0])
    cache=SnapshotCache()
    cache.read(None,config,start,first)
    tick[0]=60
    second=cache.read(None,config,start,first+timedelta(minutes=1))
    assert calls[1]==first-timedelta(seconds=300)
    assert len(second["books"])==3
    assert second["books"].set_index("source_id_key").loc["2","bid_price_1"]==52
    tick[0]=901
    reconciled=cache.read(None,config,start,first+timedelta(minutes=2))
    assert calls[-1]==start
    assert set(reconciled["books"].source_id_key)=={"1","2","3","4"}


def test_scheduler_bounds_workers_and_does_not_overlap():
    release=threading.Event()
    stocks=[SimpleNamespace(security=str(i),raw={"poll_seconds":60}) for i in range(3)]
    scheduler=Scheduler(stocks,2,clock=lambda:0)
    started=[]
    def job(stock):
        started.append(stock.security)
        release.wait(2)
        return stock.security
    try:
        scheduler.tick(job,lambda *args:None)
        scheduler.tick(job,lambda *args:None)
        assert len(scheduler.pending)==2
        assert len(set(scheduler.pending))==2
    finally:
        release.set()
        scheduler.close()
    assert len(started)==2


def test_missing_model_skips_before_source_read(system, monkeypatch):
    import trading.service as service
    stock=system.enabled()[0]
    class Connection:
        def __enter__(self): return self
        def __exit__(self,*args): pass
    monkeypatch.setattr(service,"connect_mysql",lambda *args:Connection())
    monkeypatch.setattr(service,"RuntimeRepository",lambda *args:None)
    def missing(*args):
        raise ValueError("No trained model")
    monkeypatch.setattr(service,"ready_model",missing)
    worker=StockWorker(stock,SimpleNamespace(emit=lambda *args,**kwargs:None))
    monkeypatch.setattr(worker.cache,"read",lambda *args:pytest.fail("Sources must not be read"))
    with pytest.raises(ValueError,match="No trained model"):
        worker.cycle(asof=datetime(2026,11,6,11,0))


def test_log_redacts_password_and_preserves_security_string(system,monkeypatch):
    monkeypatch.setenv("MOMENTUM_MYSQL_PASSWORD","secret-value")
    log=RunLog(system,"trading")
    log.emit("EXAMPLE","secret-value",security="00662577")
    log.close()
    content=(log.directory/"latest.jsonl").read_text(encoding="utf-8")
    assert "secret-value" not in content
    assert json.loads(content)["security"]=="00662577"


def test_historical_calendar_preserves_2025_sundays_and_excludes_old_fridays(system):
    stock=system.enabled()[0]
    assert stock.historical_date(date(2025,11,2))
    assert not stock.historical_date(date(2025,11,7))
    assert not stock.trading_date(date(2026,11,8))
    assert stock.trading_date(date(2026,11,6))


def test_daily_checkpoint_reuses_exact_inputs_and_detects_corruption(tmp_path,monkeypatch):
    import training.checkpoints as checkpoints
    from production.trend_windows import LabelSettings
    minutes=pd.DataFrame({"price_1m":[100.,101.]},index=pd.date_range("2025-06-02 10:20",periods=2,freq="min"))
    calls=[]
    def generate(frame,settings):
        calls.append(1)
        return frame.assign(Y=0),pd.DataFrame(),pd.DataFrame({"date":["2025-06-02"]})
    monkeypatch.setattr(checkpoints,"generate_offline_y",generate)
    emit=lambda *args,**kwargs:None
    first=checkpoints.label_with_checkpoints(minutes,LabelSettings(),tmp_path,emit)
    second=checkpoints.label_with_checkpoints(minutes,LabelSettings(),tmp_path,emit)
    pd.testing.assert_frame_equal(first[0],second[0])
    assert len(calls)==1
    path=next(tmp_path.rglob("*.joblib"))
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="checksum"):
        checkpoints.label_with_checkpoints(minutes,LabelSettings(),tmp_path,emit)


def test_existing_calculation_contract_mismatch_rejects_model(system,monkeypatch):
    import momentum_common.models as models
    class Registry:
        def __init__(self,*args): pass
        def active(self): return (None,{"provenance":{"calculation_contract":"different"}},None)
    monkeypatch.setattr(models,"ModelRegistry",Registry)
    with pytest.raises(ValueError,match="calculations differ"):
        models.ready_model(None,system.enabled()[0])


def test_misspelled_poll_parameter_is_not_silently_ignored(system):
    raw=deepcopy(system.raw)
    raw["securities"][0]["trading"]["poll_second"]=60
    system.path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError,match="poll_second"):
        SystemConfig(system.path)


def test_non_sql_deals_is_rejected(system):
    raw=deepcopy(system.raw)
    raw["securities"][0]["sources"]["deals"]["source"]="csv"
    system.path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError,match="SQL only"):
        SystemConfig(system.path)


def test_csv_warmup_is_cached_and_does_not_duplicate_sql_snapshots(monkeypatch):
    import momentum_common.sources as sources
    raw=books(["1","2","3"],["2026-11-04 11:00","2026-11-05 11:00","2026-11-06 11:00"],[50,50,50]).assign(trading_phase="T",security_status="A")
    warm=books(["100","101","102"],["2026-11-02 11:00","2026-11-03 11:00","2026-11-04 11:00"],[50,50,50]).assign(trading_phase="T",security_status="A")
    config=SimpleNamespace(overlap_seconds=300,refresh_seconds=900,csv_paths=[],book_identity="snapshot",
        calculations={"stage":{"historical_days":3},"trading_session":{"book_phase":"T","book_status":"A"}})
    reads=[]
    def read_csv(config,start,end,emit):
        reads.append(end)
        return warm
    def read_pair(connection,config,start,end):
        subset=raw.loc[raw.created_at.ge(start)&raw.created_at.lt(end)].copy()
        return {"books":subset,"deals":subset.copy()}
    monkeypatch.setattr(sources,"read_csv_books",read_csv)
    monkeypatch.setattr(sources,"read_pair",read_pair)
    tick=[0]
    monkeypatch.setattr(sources,"monotonic",lambda:tick[0])
    cache=SnapshotCache()
    start=datetime(2026,10,23)
    end=datetime(2026,11,6,11,0,1)
    first=cache.read(None,config,start,end)
    assert len(first["books"])==5
    tick[0]=60
    second=cache.read(None,config,start,end+timedelta(seconds=60))
    assert len(second["books"])==5
    assert second["books"].source_id_key.nunique()==5
    tick[0]=901
    third=cache.read(None,config,start,end+timedelta(seconds=120))
    assert len(third["books"])==5
    assert reads==[pd.Timestamp("2026-11-06")]


def test_shutdown_collects_finished_worker_results():
    stock=SimpleNamespace(security="00662577",raw={"poll_seconds":60})
    scheduler=Scheduler([stock],1)
    collected=[]
    scheduler.tick(lambda config:{"status":"COMPLETED"},lambda *args:None)
    scheduler.close(lambda security,future,*args:collected.append((security,future.result())))
    assert collected==[("00662577",{"status":"COMPLETED"})]
    assert not scheduler.pending


def test_error_codes_distinguish_missing_model_database_and_training_failure():
    from momentum_common.errors import failure_code
    assert failure_code(RuntimeError("MySQL connection failed with code 1045"),"CHECK_FAILED")=="DB_READ_FAILED"
    assert failure_code(ValueError("No trained model is configured"),"CHECK_FAILED")=="MODEL_NOT_READY"
    assert failure_code(ValueError("Too few labelled events, previous model retained"),"TRAINING_FAILED")=="TRAINING_FAILED"


def test_security_must_be_quoted_to_avoid_yaml_octal_conversion(system):
    raw=deepcopy(system.raw)
    raw["securities"][0]["security"]=662577
    system.path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError,match="quoted text"):
        SystemConfig(system.path)


def test_empty_sql_overlap_does_not_add_raw_server_columns(monkeypatch):
    import momentum_common.sources as sources
    base=books(["1"],["2026-11-06 10:00"],[50])
    calls=[]
    def pair(*args):
        calls.append(1)
        frame=base.copy() if len(calls)==1 else pd.DataFrame(columns=[*base.columns,"raw_server_field"])
        return {"books":frame,"deals":frame.copy()}
    monkeypatch.setattr(sources,"read_pair",pair)
    config=SimpleNamespace(overlap_seconds=300,refresh_seconds=900)
    cache=SnapshotCache()
    first=cache.read(None,config,datetime(2026,11,1),datetime(2026,11,6,11,0))
    second=cache.read(None,config,datetime(2026,11,1),datetime(2026,11,6,11,1))
    pd.testing.assert_frame_equal(first["deals"],second["deals"],check_exact=True)


def test_positive_historical_pipeline_labels_and_sql_training_artifact(system):
    from dataclasses import replace
    import numpy as np
    from training.bootstrap import calculate_history
    from production.services.labels import attach_targets
    from production.services.training import train_from_sql
    from test_runtime import MemoryRepository
    stock=system.enabled()[0]
    stock.calculations["outliers"]["min_rows_per_date"]=25
    stock.rf=replace(stock.rf,features=("Stage_time_W",),n_estimators=7,n_jobs=1)
    stock.raw["min_training_rows"]=1
    times=pd.date_range("2025-01-02 10:20",periods=41,freq="min")
    deals=pd.DataFrame(dict(created_at=times,price=np.arange(41)*.1+100,qty=np.arange(41)+1,
        jumbo=0,security_key=stock.security,source_id_key=[str(i+1) for i in range(41)],turnover=np.arange(41)+1))
    records=[]
    for day in ["2024-12-26","2024-12-29","2024-12-30","2025-01-02"]:
        for i in range(41):
            row=dict(id=str(len(records)+1),source_id_key=str(len(records)+1),security_key=stock.security,
                security_number="662577",created_at=pd.Timestamp(day+" 10:20")+pd.Timedelta(minutes=i),
                total_volume=i+1,trading_phase="T",security_status="A")
            for level in range(1,6):
                row.update({f"bid_price_{level}":100-level,f"ask_price_{level}":100+level,
                    f"bid_quantity_{level}":10000,f"ask_quantity_{level}":10000})
            records.append(row)
    # The rolling window at the open needs the previous session's tail.
    tail=dict(records[0],id='99999',source_id_key='99999',created_at=pd.Timestamp('2024-12-30 16:50'))
    records.append(tail)
    pair={"books":pd.DataFrame(records).sort_values('created_at',kind='stable'),"deals":deals}
    minutes,events,windows,summary=calculate_history(pair,stock,date(2025,1,2),date(2025,1,3),lambda *args,**kwargs:None)
    assert len(minutes)==41
    assert minutes.Y.tolist()==[2.]*15+[1.]*15+[0.]*11
    assert not events.empty
    targets=attach_targets(events,minutes,stock.rf)
    mapping={row["event_id"]:row["target"] for row in targets}
    frame=events.assign(Y_hat_at_p_t_plus_2=events.event_id.map(mapping))
    repository=MemoryRepository(frame)
    repository.states['historical_bootstrap']={'calculation_contract':stock.raw['calculation_contract']}
    result=train_from_sql(repository,stock,date(2025,12,31),datetime(2026,11,6,18),activate=False)
    assert result["reload_exact"]
    assert Path(result["model_path"]).is_file()
    assert (Path(result["model_path"]).parent/"reports/confusion_matrix_counts.csv").is_file()
    assert "active_model" not in repository.states


def test_active_architecture_has_no_retired_entrypoint_or_tool_imports():
    import ast
    assert not (ROOT/"main.py").exists()
    assert {path.name for path in (ROOT/"config").glob("*.yaml")}=={"system.yaml","mysql.yaml","NEW_SECURITY_EXAMPLE.yaml"}
    for directory in [ROOT/"production",ROOT/"common/momentum_common",ROOT/"trading",ROOT/"training"]:
        for path in directory.rglob("*.py"):
            if ".venv" in path.parts:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node,ast.ImportFrom):
                    assert not (node.module or "").startswith(("tools.","tests.")),str(path)
                if isinstance(node,ast.Import):
                    assert not any(alias.name.startswith(("tools.","tests.")) for alias in node.names),str(path)


@pytest.mark.parametrize("bounds,expected", [
    ({"start_date":"2025-11-08","end_date":"2026-11-08"}, (date(2025,11,8),date(2026,11,9))),
    ({"start_date":"2026-11-08","end_date":"2026-11-08"}, (date(2026,11,8),date(2026,11,9))),
])
def test_explicit_training_window(system, bounds, expected):
    raw = deepcopy(system.raw)
    training = raw["securities"][0]["training"]
    training.pop("calendar_year")
    training.update(bounds)
    system.path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    stock = SystemConfig(system.path).enabled()[0]
    assert stock.training_window(date(2030,1,1)) == expected


@pytest.mark.parametrize("bounds", [
    {"start_date":"2025-11-08"},
    {"end_date":"2026-11-08"},
    {"start_date":"2026-11-08","end_date":"2025-11-08"},
    {"start_date":"2025-02-30","end_date":"2026-11-08"},
    {"start_date":"2025-11-08 10:00","end_date":"2026-11-08"},
    {"start_date":"2025-11-08","end_date":"9999-12-31"},
    {"calendar_year":2025,"start_date":"2025-11-08","end_date":"2026-11-08"},
])
def test_invalid_explicit_training_dates_are_rejected(system, bounds):
    raw = deepcopy(system.raw)
    training = raw["securities"][0]["training"]
    training.pop("calendar_year")
    training.update(bounds)
    system.path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        SystemConfig(system.path)



def test_partial_history_excludes_missing_sources_and_stage_dates(system, monkeypatch):
    import training.bootstrap as module
    stock = system.enabled()[0]
    stock.training["allow_partial_history"] = True
    index = pd.to_datetime(["2025-01-05 10:20", "2025-01-06 10:20", "2025-01-07 10:20"])
    pair = {"books":pd.DataFrame({"created_at":index,"stage_ready":[True,True,False]}),
            "deals":pd.DataFrame({"jumbo":[0,0,0]})}
    monkeypatch.setattr(module,"calculate_book_stage",lambda frame,settings:frame)
    monkeypatch.setattr(module,"calculate_minute_features",lambda frame,settings:pd.DataFrame({"price_1m":[100.,101.,102.]},index=index))
    monkeypatch.setattr(module,"filter_trading_hours",lambda frame,settings:frame)
    monkeypatch.setattr(module,"calculate_stage_features",lambda *args:(pd.DataFrame(),None))
    monkeypatch.setattr(module,"join_stage_features",lambda minutes,stages:minutes)
    seen = []
    def labels(minutes,*args):
        seen.extend(minutes.index)
        return minutes.assign(Y=0),pd.DataFrame(),pd.DataFrame()
    monkeypatch.setattr(module,"label_with_checkpoints",labels)
    monkeypatch.setattr(module,"detect_outliers",lambda *args:(pd.DataFrame(),None,None))
    monkeypatch.setattr(module,"aggregate_event_areas",lambda frame:frame)
    monkeypatch.setattr(module,"enrich_event_prices",lambda frame,*args:frame)
    module.calculate_history(pair,stock,date(2025,1,5),date(2025,1,8),lambda *args,**kwargs:None,excluded_dates=["2025-01-05"])
    assert seen == [pd.Timestamp("2025-01-06 10:20")]


def test_coverage_report_distinguishes_sources_eligible_and_event_days(system,tmp_path):
    from training.coverage import save_coverage_report
    coverage = pd.DataFrame([
        dict(date="2025-01-04",expected=False,csv_books=1,sql_books=0,books=1,deals=1),
        dict(date="2025-01-05",expected=True,csv_books=1,sql_books=0,books=1,deals=1),
        dict(date="2025-01-06",expected=True,csv_books=0,sql_books=0,books=0,deals=1),
        dict(date="2025-01-07",expected=True,csv_books=1,sql_books=0,books=1,deals=0),
        dict(date="2025-01-08",expected=True,csv_books=1,sql_books=1,books=2,deals=1),
    ])
    result=save_coverage_report(tmp_path,system.enabled()[0],coverage,date(2025,1,5),date(2025,1,9),eligible_dates=["2025-01-08"],event_dates=[])
    assert result["expected_days"] == 4
    assert result["books_days"] == result["deals_days"] == 3
    assert result["both_sources_days"] == result["missing_source_days"] == 2
    assert result["eligible_minute_days"] == 1 and result["event_days"] == 0
    assert result["source_ready_but_excluded_dates"] == ["2025-01-05"]
    assert json.loads((tmp_path/"coverage_summary.json").read_text())["eligible_dates"] == ["2025-01-08"]



def test_partial_sql_training_excludes_dates_outside_prepared_history(system,monkeypatch):
    from test_runtime import MemoryRepository
    import production.services.training as module
    stock = system.enabled()[0]
    stock.eligible_training_dates = ["2025-01-06"]
    repository=MemoryRepository(pd.DataFrame({"target_date":["2025-01-05","2025-01-06"]}))
    repository.states['historical_bootstrap']={'calculation_contract':stock.raw['calculation_contract']}
    seen=[]
    class StopAfterSelection(Exception): pass
    def select(events, config):
        seen.extend(events.target_date.tolist())
        raise StopAfterSelection()
    monkeypatch.setattr(module,"training_events",select)
    with pytest.raises(StopAfterSelection):
        module.train_from_sql(repository,stock,date(2025,12,31),datetime(2026,11,9,20),activate=False)
    assert seen == ["2025-01-06"]


def test_training_report_keeps_unknown_days_distinct_from_zero(system):
    from training.reporting import write_training_report
    path=write_training_report(system,"report-test",[])
    assert path.is_file()
    report=json.loads(path.with_name("training_report.json").read_text(encoding="utf-8"))
    assert len(report) == len(system.enabled())
    assert all(row["status"]=="PENDING" and row["training"]=={} for row in report)


@pytest.mark.parametrize("day,expected", [
    (date(2026,11,9),datetime(2026,11,4)),
    (date(2026,11,10),datetime(2026,11,5)),
    (date(2026,11,11),datetime(2026,11,6)),
    (date(2026,11,12),datetime(2026,11,9)),
    (date(2026,11,13),datetime(2026,11,10)),
    (date(2025,11,3),datetime(2025,10,29)),
])
def test_live_history_counts_previous_trading_dates(system,day,expected):
    stock=system.enabled()[0]
    stock.raw["history_days"]=3
    assert stock.source_history_start(day)==expected


def test_live_history_skips_configured_holiday(system):
    stock=system.enabled()[0]
    stock.raw["history_days"]=3
    stock.schedule["excluded_dates"]=["2026-11-06"]
    assert stock.source_history_start(date(2026,11,10))==datetime(2026,11,4)


def test_live_cycle_uses_trading_date_history_bound(system):
    from production.services.live import live_cycle
    from test_runtime import MemoryRepository
    stock=system.enabled()[0]
    stock.raw["history_days"]=3
    calls=[]
    def read(connection,config,start,end):
        calls.append((start,end))
        return {"books":pd.DataFrame(),"deals":pd.DataFrame()}
    result=live_cycle(MemoryRepository(),stock,datetime(2026,11,10,12),source_reader=read)
    assert result["status"]=="WAITING_FOR_SOURCES"
    assert calls==[(datetime(2026,11,5),datetime(2026,11,10,12,0,0,1))]


def test_history_change_keeps_model_contract_validation(system):
    from momentum_common.models import verify_calculation_contract
    raw=deepcopy(system.raw)
    raw["securities"]=[raw["securities"][0]]
    raw["securities"][0]["trading"]["allow_model_history_window_change"]=False
    raw["securities"][0]["history_days"]=14
    system.path.write_text(yaml.safe_dump(raw),encoding="utf-8")
    old=SystemConfig(system.path).enabled()[0]
    raw["securities"][0]["history_days"]=3
    system.path.write_text(yaml.safe_dump(raw),encoding="utf-8")
    new=SystemConfig(system.path).enabled()[0]
    with pytest.raises(ValueError,match="retrain before trading"):
        verify_calculation_contract({"provenance":{"calculation_contract":old.raw["calculation_contract"]}},new)



def test_worker_keeps_live_session_across_new_connections_and_resets_on_restart(system,monkeypatch):
    import trading.service as service
    import production.services.live as live
    from test_runtime import MemoryRepository
    from production.rf_dataset import RFSettings
    stock=system.enabled()[0]
    stock.rf=RFSettings(features=("diff1",),n_estimators=1,n_jobs=1)
    stock.now=lambda:datetime.min
    source=pd.DataFrame({"source_id_key":["1"]})
    snapshots=[]
    shared=MemoryRepository()
    class Connection:
        def __enter__(self):return self
        def __exit__(self,*args):pass
    class Cache:
        last_query={"full_refresh":True}
        def __init__(self,**kwargs):pass
        def read(self,*args):return {"books":source,"deals":source}
    def repository(*args):
        result=MemoryRepository()
        result.states=shared.states
        result.saved_events=shared.saved_events
        result.predictions=shared.predictions
        return result
    monkeypatch.setattr(service,"connect_mysql",lambda *args:Connection())
    monkeypatch.setattr(service,"RuntimeRepository",repository)
    monkeypatch.setattr(service,"SnapshotCache",Cache)
    monkeypatch.setattr(service,"ready_model",lambda *args:(object(),{"model_id":"test"},stock.rf))
    monkeypatch.setattr(live,"process_snapshot",lambda *args:(source,snapshots))
    calls=[]
    def predict(*args):
        calls.append(1)
        return pd.DataFrame({"RF_prediction":[2],"RF_probability_-2":[.1],"RF_probability_0":[.2],"RF_probability_2":[.7]})
    monkeypatch.setattr(live,"predict_rf",predict)
    log=SimpleNamespace(emit=lambda *args,**kwargs:None)
    worker=StockWorker(stock,log)
    assert worker.cycle(asof=datetime(2026,11,10,16,27))["status"]=="INITIALIZED"
    snapshots.append(dict(event_id=1,security_key=stock.security,target_date=pd.Timestamp("2026-11-10"),event_start=pd.Timestamp("2026-11-10 16:27"),event_end=pd.Timestamp("2026-11-10 16:28"),event_volume_time=pd.Timestamp("2026-11-10 16:28"),event_confirm_time=pd.Timestamp("2026-11-10 16:27"),event_status="CONFIRMED",diff1=-3.))
    assert worker.cycle(asof=datetime(2026,11,10,16,28))["pending_prediction_delay"]==1
    snapshots[0]["diff1"]=-9.
    assert worker.cycle(asof=datetime(2026,11,10,16,29))["predictions"]==1
    restarted=StockWorker(stock,log)
    assert restarted.cycle(asof=datetime(2026,11,10,16,30))["status"]=="INITIALIZED"
    assert calls==[1] and len(shared.predictions)==1
    assert shared.saved_events[1][1]["diff1"]==-3.


def test_prediction_delay_is_configurable_without_invalidating_model_contract(system):
    raw = deepcopy(system.raw)
    before = system.enabled()[0].raw["calculation_contract"]
    raw["securities"][0]["trading"]["prediction_delay_minutes"] = 2
    system.path.write_text(yaml.safe_dump(raw))
    updated = SystemConfig(system.path)
    assert updated.enabled()[0].raw["prediction_delay_minutes"] == 2
    assert updated.enabled()[0].raw["calculation_contract"] == before
    assert "prediction_delay_minutes" not in updated.enabled()[0].schedule


@pytest.mark.parametrize("value",[-1,True,1.5])
def test_invalid_prediction_delay_is_rejected(system,value):
    raw = deepcopy(system.raw)
    raw["securities"][0]["trading"]["prediction_delay_minutes"] = value
    system.path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError,match="prediction_delay_minutes"):
        SystemConfig(system.path)

"""Immediate-first SQL jobs, durable recovery and zero live Excel access."""
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, date
from types import SimpleNamespace
import json

import pandas as pd
import pytest

from test_runtime import runtime_config, MemoryRepository, labelled_events
from test_state_events import Connection as BaseConnection, Cursor as BaseCursor
from test_live_once_per_event import event
from production.database.live_repository import LiveRepository
from production.database.prediction_jobs import PredictionJobs, REQUIRED
from production.event_features import EXPORT_COLUMNS, TIME_COLUMNS
from production.model_registry import ModelRegistry
from production.services.training import train_from_sql
from production.realtime.live_events import select_live_events, TRACKING_SLOT
from trading.job_cycle import dispatch_sql_events, RECOVERY_KEY


class Cursor(BaseCursor):
    def execute(self,sql,parameters=()):
        sql=sql.replace('ON DUPLICATE KEY UPDATE prediction_id=prediction_id','ON CONFLICT DO NOTHING')
        sql=sql.replace('ON DUPLICATE KEY UPDATE security_key=security_key','ON CONFLICT(security_key,target_date,event_id) DO NOTHING')
        return super().execute(sql,parameters)


class Connection(BaseConnection):
    def cursor(self):
        return Cursor(self)


@pytest.fixture
def live(runtime_config,monkeypatch):
    import trading.shared_cycle as prediction
    import trading.job_cycle as cycle_module
    connection=Connection()
    owner=runtime_config
    owner.source_security=owner.security
    owner.db=SimpleNamespace(database='main')
    owner.raw.update(outlier_metadata_storage='state',prediction_jobs_table='jobs',prediction_delay_minutes=2)
    owner.tables={'outliers':'outliers','predictions':'predictions'}
    owner.table=lambda name:name
    columns=[]
    for name in EXPORT_COLUMNS:
        kind='TEXT' if name in TIME_COLUMNS or name in {'security_key','target_date','event_relation','move_outlier_reason_first','stage_dummy_signal_first'} else 'REAL'
        columns.append(f'`{name}` {kind}')
    connection.database.execute('CREATE TABLE outliers ('+','.join(columns)+',UNIQUE(security_key,target_date,event_id))')
    connection.database.execute("CREATE TABLE predictions (prediction_id INTEGER PRIMARY KEY,security_key TEXT,target_date TEXT,event_id INTEGER,event_revision INTEGER,model_id TEXT,prediction_time TEXT,signal INTEGER,probability_minus_2 REAL,probability_0 REAL,probability_2 REAL,feature_values_json TEXT,event_snapshot_json TEXT,feature_policy TEXT,no_2_minutes INTEGER,status TEXT DEFAULT 'ACTIVE',UNIQUE(security_key,target_date,event_id,event_revision,model_id))")
    connection.database.execute('CREATE TABLE jobs (security_key TEXT,source_security_key TEXT,target_date TEXT,event_id INTEGER,model_id TEXT,predict_after TEXT,status TEXT,attempts INTEGER,last_error TEXT,created_at TEXT,updated_at TEXT,UNIQUE(security_key,target_date,event_id))')
    original=deepcopy(owner)
    star=deepcopy(owner)
    star.security+='**'
    star.rf=replace(star.rf,target='Y_hat',features=('diff1',))
    star.raw['prediction_delay_minutes']=0
    source=LiveRepository(connection,owner,{})
    source._outlier_columns=set(EXPORT_COLUMNS)
    repositories={stock.security:LiveRepository(connection,stock,{}) for stock in [original,star]}
    ready={stock.security:(object(),{'model_id':'star-model' if stock is star else 'base-model','security':stock.security},stock.rf) for stock in [original,star]}
    errors=[]
    monkeypatch.setattr(prediction,'predict_rf',lambda *args:pd.DataFrame({'RF_prediction':[2],
        'RF_probability_-2':[.1],'RF_probability_0':[.2],'RF_probability_2':[.7]}))
    monkeypatch.setattr(prediction,'refresh_prediction_prices',lambda value,*args:dict(value))
    monkeypatch.setattr(cycle_module,'refresh_prediction_prices',lambda value,*args:dict(value))
    jobs=PredictionJobs(connection,owner)
    session='sql-session'
    source.memory[TRACKING_SLOT]=select_live_events(None,[],owner,datetime(2026,11,5,10,59),datetime(2026,11,5,10,59),session).state
    def run(now,session_id=session):
        return dispatch_sql_events(source,owner,[original,star],repositories,ready,jobs,pd.DataFrame(),
            [event(owner)],now,session_id,lambda stock,exc:errors.append((stock.security,str(exc))))
    return SimpleNamespace(connection=connection,source=source,original=original,star=star,
        repositories=repositories,ready=ready,jobs=jobs,run=run,errors=errors)


def test_star_commits_before_first_job_insert_and_original_waits(live):
    result=live.run(datetime(2026,11,5,11,1))
    rows=live.connection.database.execute('SELECT security_key,no_2_minutes FROM predictions').fetchall()
    assert rows==[(live.original.security,1)]
    job=live.connection.database.execute('SELECT security_key,status,predict_after,model_id FROM jobs').fetchone()
    assert job==(live.original.security,'PENDING','2026-11-05T11:03:00','base-model')
    calls=live.connection.calls
    assert next(i for i,s in enumerate(calls) if s.startswith('INSERT INTO predictions')) < next(i for i,s in enumerate(calls) if 'INSERT INTO `main`.`jobs`' in s)
    live.run(datetime(2026,11,5,11,3))
    assert live.connection.database.execute('SELECT status,attempts FROM jobs').fetchone()==('DONE',1)
    assert live.connection.database.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]==2
    live.run(datetime(2026,11,5,11,4))
    assert live.connection.database.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]==2
    assert live.connection.database.execute('SELECT COUNT(*) FROM outliers').fetchone()[0]==1


def test_failed_star_stops_original_and_does_not_automatically_retry(live,monkeypatch):
    repo=live.repositories[live.star.security]
    monkeypatch.setattr(repo,'save_prediction',lambda *args:(_ for _ in ()).throw(RuntimeError('Star SQL failed')))
    live.run(datetime(2026,11,5,11,3))
    assert live.connection.database.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]==0
    assert live.connection.database.execute('SELECT security_key,status FROM jobs').fetchall()==[(live.star.security,'FAILED')]
    live.run(datetime(2026,11,5,11,4))
    assert live.connection.database.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]==0
    assert live.errors


def test_pending_original_survives_loss_of_all_ram(live):
    live.run(datetime(2026,11,5,11,1))
    live.source.memory.clear()
    live.run(datetime(2026,11,5,11,3),'restarted')
    assert live.connection.database.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]==2
    assert live.connection.database.execute('SELECT status FROM jobs').fetchone()[0]=='DONE'


def test_recovery_after_star_commit_but_before_job_insert(live,monkeypatch):
    enqueue=live.jobs.enqueue
    monkeypatch.setattr(live.jobs,'enqueue',lambda *args,**kwargs:(_ for _ in ()).throw(RuntimeError('Job insert failed')))
    with pytest.raises(RuntimeError,match='Job insert failed'):
        live.run(datetime(2026,11,5,11,1))
    assert live.connection.database.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]==1
    assert live.connection.database.execute('SELECT COUNT(*) FROM jobs').fetchone()[0]==0
    monkeypatch.setattr(live.jobs,'enqueue',enqueue)
    live.source.memory.clear()
    live.run(datetime(2026,11,5,11,3),'restarted')
    assert live.connection.database.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]==2
    assert live.connection.database.execute('SELECT COUNT(*) FROM jobs').fetchone()[0]==1


def test_prediction_and_job_completion_roll_back_together(live,monkeypatch):
    live.run(datetime(2026,11,5,11,1))
    finish=live.jobs.finish
    def fail_done(job,now,error=None):
        if error is None: raise RuntimeError('Job completion failed')
        return finish(job,now,error)
    monkeypatch.setattr(live.jobs,'finish',fail_done)
    live.run(datetime(2026,11,5,11,3))
    assert live.connection.database.execute('SELECT security_key FROM predictions').fetchall()==[(live.original.security,)]
    assert live.connection.database.execute('SELECT status FROM jobs').fetchone()[0]=='FAILED'


def test_previous_day_pending_task_is_failed_without_publication(live):
    live.run(datetime(2026,11,5,11,1))
    live.source.memory.clear()
    live.run(datetime(2026,11,6,11,3),'tomorrow')
    assert live.connection.database.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]==1
    assert live.connection.database.execute('SELECT status,last_error FROM jobs').fetchone()[0]=='FAILED'


def test_live_repository_never_instantiates_excel(live,monkeypatch):
    monkeypatch.setattr('production.excel_state.ExcelState.__init__',lambda *args:pytest.fail('Trading must not open Excel'))
    repo=LiveRepository(live.connection,live.original,{})
    with repo.transaction():
        repo.put_state('test',{'x':1},datetime(2026,11,5))
    assert repo.get_state('test')=={'x':1}
    live.run(datetime(2026,11,5,11,1))


def test_model_activation_writes_lightweight_pointer_and_live_loads_without_excel(runtime_config,tmp_path,monkeypatch):
    runtime_config.raw['active_model_file']=str(tmp_path/'active_model.json')
    result=train_from_sql(MemoryRepository(labelled_events(runtime_config)),runtime_config,date(2026,11,5),datetime(2026,11,6,18))
    class ForbiddenState:
        def get_state(self,*args): pytest.fail('Live model selection must not read workbook state')
    bundle=ModelRegistry(ForbiddenState(),runtime_config).active()
    assert bundle[1]['model_id']==result['model_id']
    pointer=json.loads((tmp_path/'active_model.json').read_text())
    assert pointer['security']==runtime_config.security


def test_jobs_require_a_unique_identity_index(live):
    class Cursor:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def execute(self,sql,args):
            self.rows=[(name,) for name in REQUIRED] if 'COLUMNS' in sql else []
        def fetchall(self):return self.rows
    connection=SimpleNamespace(cursor=Cursor,rollback=lambda:None)
    with pytest.raises(ValueError,match='requires UNIQUE'):
        PredictionJobs(connection,live.original).validate()



def test_failed_original_is_not_requeued_on_restart(live,monkeypatch):
    live.run(datetime(2026,11,5,11,1))
    publish=live.repositories[live.original.security].save_prediction
    monkeypatch.setattr(live.repositories[live.original.security],'save_prediction',lambda *args:(_ for _ in ()).throw(RuntimeError('Original prediction failed')))
    live.run(datetime(2026,11,5,11,3))
    assert live.connection.database.execute('SELECT status FROM jobs').fetchone()[0]=='FAILED'
    monkeypatch.setattr(live.repositories[live.original.security],'save_prediction',publish)
    live.source.memory.clear()
    live.run(datetime(2026,11,5,11,4),'restarted')
    assert live.connection.database.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]==1
    assert live.connection.database.execute('SELECT status FROM jobs').fetchone()[0]=='FAILED'


def test_missing_star_model_stops_original_scheduling(live):
    del live.ready[live.star.security]
    live.run(datetime(2026,11,5,11,1))
    assert live.connection.database.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]==0
    assert live.connection.database.execute('SELECT security_key,status,model_id FROM jobs').fetchall()==[(live.star.security,'FAILED','UNAVAILABLE')]


def test_queued_model_is_not_silently_replaced_with_new_active_model(live):
    live.run(datetime(2026,11,5,11,1))
    model,metadata,settings=live.ready[live.original.security]
    live.ready[live.original.security]=(model,dict(metadata,model_id='new-model'),settings)
    live.run(datetime(2026,11,5,11,3))
    assert live.connection.database.execute('SELECT model_id,status FROM jobs').fetchone()==('base-model','FAILED')
    assert live.connection.database.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]==1


def test_live_row_without_workbook_metadata_is_relabelled_not_frozen():
    from production.database.state_events import load_events
    from production.services.labels import attach_targets
    from production.rf_dataset import RFSettings
    day=pd.Timestamp('2026-11-05')
    frame=pd.DataFrame([dict(security_key='00662577',target_date=day,event_id=1000660,
        event_volume_time=day+pd.Timedelta(hours=11),event_start=day+pd.Timedelta(hours=11),
        event_end=day+pd.Timedelta(hours=11,minutes=1),Y_agg=-1,Y_hat=0)])
    repo=SimpleNamespace(config=SimpleNamespace(raw={'live_sql_jobs':True}),
        excel=SimpleNamespace(scan=lambda *args:{}))
    result=load_events(repo,frame,date(2026,11,5),date(2026,11,6))
    assert result.iloc[0]['event_status']=='CONFIRMED'
    minutes=pd.DataFrame({'Y':[2,2,2],'price_1m':[100,101,102]},index=pd.date_range(day+pd.Timedelta(hours=11),periods=3,freq='min'))
    labels=attach_targets(result,minutes,RFSettings(target='Y_hat'))
    assert labels[0]['Y']==2 and labels[0]['Y_hat']==2



def test_original_already_due_is_published_after_star(live):
    live.run(datetime(2026,11,5,11,3))
    rows=live.connection.database.execute('SELECT security_key,no_2_minutes FROM predictions ORDER BY prediction_id').fetchall()
    assert rows==[(live.original.security,1),(live.original.security,0)]
    assert live.connection.database.execute('SELECT status FROM jobs').fetchone()[0]=='DONE'


def test_pointer_keeps_only_one_previous_selection(runtime_config,tmp_path):
    runtime_config.raw['active_model_file']=str(tmp_path/'active_model.json')
    repository=MemoryRepository(labelled_events(runtime_config))
    result=train_from_sql(repository,runtime_config,date(2026,11,5),datetime(2026,11,6,18))
    registry=ModelRegistry(repository,runtime_config)
    for _ in range(3):
        registry.activate(result['model_path'],datetime(2026,11,6,18))
    pointer=json.loads((tmp_path/'active_model.json').read_text())
    assert pointer['previous']['model_id']==result['model_id']
    assert 'previous' not in pointer['previous']



def test_job_audit_timestamps_use_actual_write_clock(live):
    clock=[datetime(2026,11,5,11,1,8)]
    live.source.config.now=lambda:clock[0]
    descriptor=dict(security_key=live.original.security,model_id='base-model',predict_after=datetime(2026,11,5,11,3))
    with live.source.transaction():
        live.jobs.enqueue(descriptor,event(live.source.config),datetime(2026,11,5,11,1))
    job=live.jobs.pending(date(2026,11,5))[0]
    assert live.connection.database.execute('SELECT created_at FROM jobs').fetchone()[0]=='2026-11-05T11:01:08'
    clock[0]=datetime(2026,11,5,11,3,12)
    with live.source.transaction():
        live.jobs.finish(job,datetime(2026,11,5,11,3))
    assert live.connection.database.execute('SELECT updated_at FROM jobs').fetchone()[0]=='2026-11-05T11:03:12'


def test_fast_snapshot_records_outlier_save_time(live):
    live.run(datetime(2026,11,5,11,1))
    snapshot=json.loads(live.connection.database.execute('SELECT event_snapshot_json FROM predictions').fetchone()[0])
    assert snapshot['outlier_saved_at']=='2026-11-05T11:01:00'
    assert snapshot['security_key']==live.original.security
    assert snapshot['no_2_minutes']==1

def test_old_job_due_cannot_publish_before_event_end_plus_two_minutes(live):
    live.run(datetime(2026,11,5,11,1))
    live.connection.database.execute("UPDATE outliers SET event_end='2026-11-05T11:01:30.500'")
    live.run(datetime(2026,11,5,11,3,30,499000))
    assert live.connection.database.execute('SELECT no_2_minutes FROM predictions').fetchall()==[(1,)]
    assert live.connection.database.execute('SELECT status FROM jobs').fetchone()==('PENDING',)
    live.run(datetime(2026,11,5,11,3,30,500000))
    assert live.connection.database.execute('SELECT no_2_minutes FROM predictions ORDER BY no_2_minutes').fetchall()==[(0,),(1,)]


def test_prediction_quotes_use_saved_outlier_and_prediction_time(live):
    database = live.connection.database
    for column in ("ask_price_1", "bid_price_1"):
        database.execute(f"ALTER TABLE outliers ADD COLUMN {column} REAL")
    for column in ("outlier_ask_price_1", "outlier_bid_price_1", "ask_price_1", "bid_price_1"):
        database.execute(f"ALTER TABLE predictions ADD COLUMN {column} REAL")
    database.execute("CREATE TABLE books (id INTEGER, security_number INTEGER, created_at TEXT, ask_price_1 REAL, bid_price_1 REAL)")
    physical = live.original.security
    day = date(2026, 11, 5)
    live.source._outlier_columns.update({"ask_price_1", "bid_price_1"})
    with live.source.transaction():
        live.source.save_event(
            dict(target_date=day, event_id=1000660, event_status="CONFIRMED",
                 event_confirm_time=datetime(2026, 11, 5, 11), ask_price1=101, bid_price1=100),
            datetime(2026, 11, 5, 11), "test",
        )
    database.executemany("INSERT INTO books VALUES (?,?,?,?,?)", [
        (1, int(physical), "2026-11-05T11:01:00", 103, 102),
        (2, int(physical), "2026-11-05T11:01:00", 104, 103),
        (3, int(physical), "2026-11-05T11:03:00", 105, 104),
        (4, int(physical)+1, "2026-11-05T11:03:00", 999, 998),
    ])
    database.commit()
    event_row = dict(target_date=day, event_id=1000660, ask_price1=999)
    predicted = {"RF_prediction": 2, "RF_probability_-2": .1,
                 "RF_probability_0": .2, "RF_probability_2": .7}
    for stock, minute in ((live.star, 1), (live.original, 3)):
        repository = live.repositories[stock.security]
        stock.raw["live_sql_jobs"] = True
        repository._outlier_columns = {"ask_price_1", "bid_price_1"}
        stock.sources = {"books": SimpleNamespace(table="books", security_column="security_number",
                        id_column="id", aliases={}, source_security=int)}
        with repository.transaction():
            repository.lock_source_event(event_row)
            assert repository.save_prediction(event_row, 1, {}, predicted,
                {"model_id": str(minute)}, datetime(2026, 11, 5, 11, minute), "test")
    rows = database.execute(
        "SELECT outlier_ask_price_1,outlier_bid_price_1,ask_price_1,bid_price_1 "
        "FROM predictions ORDER BY prediction_time").fetchall()
    assert rows == [(101, 100, 104, 103), (101, 100, 105, 104)]


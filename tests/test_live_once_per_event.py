"""One committed prediction per confirmed event, with live Outliers updates."""
from datetime import date, datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from test_runtime import MemoryRepository, runtime_config
from test_state_events import Connection as SQLConnection, Cursor as SQLCursor
from production.database.repositories import RuntimeRepository
from production.services.live import live_cycle


def event(config, identity=1000660):
    return dict(security_key=config.security,target_date=pd.Timestamp("2026-11-05"),event_id=identity,
                event_start=pd.Timestamp("2026-11-05 11:00"),event_end=pd.Timestamp("2026-11-05 11:01"),
                event_volume_time=pd.Timestamp("2026-11-05 11:00"),event_confirm_time=pd.Timestamp("2026-11-05 11:01"),
                event_status="CONFIRMED",diff1=-3.,vwap_slope1=-1.,Stage_time_B=2.,dummy_A=0)


def prepare(monkeypatch,config,signal=2):
    import production.services.live as module
    source=pd.DataFrame({"source_id_key":["1"]})
    snapshots=[event(config)]
    calls=[]
    monkeypatch.setattr(module,"read_pair",lambda *args:{"books":source,"deals":source})
    monkeypatch.setattr(module,"process_snapshot",lambda *args:(source,snapshots))
    def predict(*args):
        calls.append(1)
        return pd.DataFrame({"RF_prediction":[signal],"RF_probability_-2":[.2],"RF_probability_0":[.3],"RF_probability_2":[.5]})
    monkeypatch.setattr(module,"predict_rf",predict)
    class Registry:
        identity="first-model"
        def active(self): return object(),{"model_id":self.identity},config.rf
    return snapshots,calls,Registry()


@pytest.mark.parametrize("signal",[-2,0,2])
def test_revisions_restart_and_model_change_do_not_repeat_prediction(runtime_config,monkeypatch,signal):
    snapshots,calls,registry=prepare(monkeypatch,runtime_config,signal)
    repository=MemoryRepository()
    repository.prime_live(runtime_config,datetime(2026,11,5,10,59))
    now=datetime(2026,11,5,11,2)
    assert live_cycle(repository,runtime_config,now,registry)["predictions"]==1
    snapshots[0]["diff1"]=-8.
    assert live_cycle(repository,runtime_config,now,registry)["predictions"]==0
    assert repository.saved_events[snapshots[0]["event_id"]][1]["diff1"]==-3.
    restarted=MemoryRepository()
    restarted.prime_live(runtime_config,datetime(2026,11,5,10,59))
    restarted.predictions=repository.predictions
    registry.identity="second-model"
    snapshots[0]["diff1"]=-12.
    result=live_cycle(restarted,runtime_config,now,registry)
    assert result["predictions"]==0 and result["changed"]==1
    assert len(restarted.predictions)==1 and len(calls)==1
    assert restarted.predictions[0][3]["RF_prediction"]==signal
    assert restarted.saved_events[snapshots[0]["event_id"]][1]["diff1"]==-12.
    new_event=event(runtime_config,identity=1000661)
    new_event.update(event_volume_time=pd.Timestamp("2026-11-05 11:03"),event_confirm_time=pd.Timestamp("2026-11-05 11:02"),event_start=pd.Timestamp("2026-11-05 11:02"),event_end=pd.Timestamp("2026-11-05 11:03"))
    snapshots.append(new_event)
    assert live_cycle(restarted,runtime_config,datetime(2026,11,5,11,3),registry)["predictions"]==1
    assert len(calls)==2


def test_volume_only_candidate_is_not_published(runtime_config,monkeypatch):
    snapshots,calls,registry=prepare(monkeypatch,runtime_config)
    snapshots[0].update(event_status="PRELIMINARY",event_confirm_time=pd.NaT,event_relation="pending")
    repository=MemoryRepository()
    repository.prime_live(runtime_config,datetime(2026,11,5,10,59))
    result=live_cycle(repository,runtime_config,datetime(2026,11,5,11,2),registry)
    assert result["pending_confirmation"]==1 and result["events"]==0
    assert repository.saved_events=={} and repository.predictions==[] and calls==[]
    snapshots[0].update(event_status="CONFIRMED",event_confirm_time=pd.Timestamp("2026-11-05 11:01"))
    result=live_cycle(repository,runtime_config,datetime(2026,11,5,11,2),registry)
    assert result["events"]==1 and result["predictions"]==1


def test_confirmed_outlier_predicts_immediately_with_missing_features_once(runtime_config,monkeypatch):
    runtime_config.rf=SimpleNamespace(features=("pct_change_p_t_plus_2_vs_p_t",))
    runtime_config.raw["prediction_delay_minutes"]=0
    snapshots,calls,registry=prepare(monkeypatch,runtime_config,signal=0)
    live_minutes=pd.DataFrame({"price_1m":[100.]},index=pd.to_datetime(["2026-11-05 11:00"]))
    monkeypatch.setattr("production.services.live.process_snapshot",lambda *args:(live_minutes,snapshots))
    snapshots[0]["pct_change_p_t_plus_2_vs_p_t"]=None
    repository=MemoryRepository()
    repository.prime_live(runtime_config,datetime(2026,11,5,10,59))
    first=live_cycle(repository,runtime_config,datetime(2026,11,5,11,1),registry)
    assert len(repository.saved_events)==1 and first["pending_price_inputs"]==0
    assert first["predictions"]==1 and first["imputed_predictions"]==1 and calls==[1]
    snapshots[0]["pct_change_p_t_plus_2_vs_p_t"]=0.
    live_minutes.loc[pd.Timestamp("2026-11-05 11:02"),"price_1m"]=100.
    assert live_cycle(repository,runtime_config,datetime(2026,11,5,11,2),registry)["predictions"]==0
    snapshots[0]["pct_change_p_t_plus_2_vs_p_t"]=None
    last=live_cycle(repository,runtime_config,datetime(2026,11,5,11,3),registry)
    assert last["predictions"]==0 and last["pending_price_inputs"]==0 and len(calls)==1


def test_failed_transaction_can_retry_without_losing_event(runtime_config,monkeypatch):
    snapshots,calls,registry=prepare(monkeypatch,runtime_config)
    class FailingRepository(MemoryRepository):
        fail=True
        def save_prediction(self,*args):
            result=super().save_prediction(*args)
            if self.fail: raise RuntimeError("before commit")
            return result
    repository=FailingRepository()
    repository.prime_live(runtime_config,datetime(2026,11,5,10,59))
    with pytest.raises(RuntimeError,match="before commit"):
        live_cycle(repository,runtime_config,datetime(2026,11,5,11,2),registry)
    assert repository.predictions==[] and repository.saved_events=={}
    repository.fail=False
    assert live_cycle(repository,runtime_config,datetime(2026,11,5,11,2),registry)["predictions"]==1
    assert len(repository.predictions)==1


class Cursor(SQLCursor):
    def execute(self,sql,parameters=()):
        sql=sql.replace("ON DUPLICATE KEY UPDATE prediction_id=prediction_id","ON CONFLICT DO NOTHING")
        return super().execute(sql,parameters)


class Connection(SQLConnection):
    def cursor(self): return Cursor(self)


@pytest.fixture
def sql_repository():
    connection=Connection()
    connection.database.execute("CREATE TABLE predictions (prediction_id INTEGER PRIMARY KEY,security_key TEXT,target_date TEXT,event_id INTEGER,event_revision INTEGER,model_id TEXT,prediction_time TEXT,signal INTEGER,probability_minus_2 REAL,probability_0 REAL,probability_2 REAL,feature_values_json TEXT,event_snapshot_json TEXT,feature_policy TEXT,no_2_minutes INTEGER NOT NULL DEFAULT 0,status TEXT DEFAULT 'ACTIVE',UNIQUE(security_key,target_date,event_id,event_revision,model_id))")
    config=SimpleNamespace(raw={},security="00662577",table=lambda name:"predictions")
    return RuntimeRepository(connection,config)


def test_sql_guard_uses_event_identity_across_revisions_models_dates_and_securities(sql_repository):
    repository=sql_repository
    source=dict(target_date=date(2026,11,5),event_id=1,event_status="CONFIRMED")
    values={"RF_prediction":2,"RF_probability_-2":.1,"RF_probability_0":.2,"RF_probability_2":.7}
    def save(revision,model):
        with repository.transaction():
            return repository.save_prediction(source,revision,{"diff1":-3},values,{"model_id":model},datetime(2026,11,5,11),"test")
    assert save(1,"first") is True
    original=repository.connection.database.execute("SELECT * FROM predictions").fetchone()
    repository=RuntimeRepository(repository.connection,repository.config)
    assert save(2,"second") is False
    assert repository.connection.database.execute("SELECT * FROM predictions").fetchone()==original
    assert not any("SUPERSEDED" in sql for sql in repository.connection.calls)
    repository.connection.database.execute("UPDATE predictions SET status='RETRACTED'")
    repository.connection.database.commit()
    assert save(3,"third") is False
    source["target_date"]=date(2026,11,6)
    assert save(1,"first") is True
    repository.config.security="00224014"
    assert save(1,"first") is True
    source["event_id"]=2
    assert save(1,"first") is True
    assert repository.connection.database.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]==4


def test_real_rf_uses_its_fitted_median_and_publishes_without_future_price(runtime_config, monkeypatch):
    from production.rf_dataset import RFSettings
    from production.rf_model import train_rf, predict_rf
    from production.realtime.prediction_inputs import IMMEDIATE_POLICY
    runtime_config.rf = RFSettings(features=("pct_change_p_t_plus_2_vs_p_t",), n_estimators=7, n_jobs=1)
    runtime_config.raw["prediction_delay_minutes"] = 0
    snapshots, _, _ = prepare(monkeypatch, runtime_config)
    snapshots[0]["pct_change_p_t_plus_2_vs_p_t"] = None
    minutes = pd.DataFrame({"price_1m":[100.]},index=pd.to_datetime(["2026-11-05 11:00"]))
    monkeypatch.setattr("production.services.live.process_snapshot",lambda *args:(minutes,snapshots))
    monkeypatch.setattr("production.services.live.predict_rf",predict_rf)
    training = pd.DataFrame({"pct_change_p_t_plus_2_vs_p_t":[-10.,-5.,0.,5.,10.],
                             runtime_config.rf.target:[-2,-2,0,2,2]})
    model = train_rf(training, runtime_config.rf)
    assert model.named_steps["imputer"].statistics_.tolist() == [0.]
    expected = predict_rf(model,pd.DataFrame({"pct_change_p_t_plus_2_vs_p_t":[0.]}),runtime_config.rf.features).iloc[0]
    class Registry:
        def active(self):return model,{"model_id":"fitted"},runtime_config.rf
    repository = MemoryRepository()
    repository.prime_live(runtime_config,datetime(2026,11,5,10,59))
    first = live_cycle(repository,runtime_config,datetime(2026,11,5,11,1),Registry())
    assert first["predictions"]==1 and first["imputed_predictions"]==1
    assert first["feature_policy"]==IMMEDIATE_POLICY
    assert pd.isna(repository.saved_events[1000660][1]["pct_change_p_t_plus_2_vs_p_t"])
    assert repository.predictions[0][3] == expected.to_dict()
    minutes.loc[pd.Timestamp("2026-11-05 11:02"),"price_1m"] = 100000.
    second = live_cycle(repository,runtime_config,datetime(2026,11,5,11,2),Registry())
    assert second["predictions"]==0 and len(repository.predictions)==1


def test_model_failure_rolls_back_outlier_and_tracking(runtime_config,monkeypatch):
    snapshots, _, registry = prepare(monkeypatch,runtime_config)
    repository = MemoryRepository()
    repository.prime_live(runtime_config,datetime(2026,11,5,10,59))
    def fail(*args):
        raise ValueError("model failed")
    monkeypatch.setattr("production.services.live.predict_rf",fail)
    with pytest.raises(ValueError,match="model failed"):
        live_cycle(repository,runtime_config,datetime(2026,11,5,11,1),registry)
    assert repository.saved_events=={} and repository.predictions==[]
    assert repository.states["live_event_tracking"]["tracked"]=={}


def test_missing_model_cannot_write_an_outlier_without_prediction(runtime_config,monkeypatch):
    prepare(monkeypatch,runtime_config)
    repository = MemoryRepository()
    class Registry:
        def active(self):return None
    with pytest.raises(ValueError,match="No trained model"):
        live_cycle(repository,runtime_config,datetime(2026,11,5,11,1),Registry())
    assert repository.saved_events=={} and repository.predictions==[]

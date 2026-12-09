"""Source and output isolation for literal two-star model variants."""
from copy import deepcopy
from datetime import datetime,date
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
import json
import pandas as pd
import pytest
import yaml

from test_two_projects import system
from test_runtime import runtime_config, MemoryRepository, labelled_events
from test_state_events import repository,event
from test_live_once_per_event import prepare,sql_repository
from test_runtime_sql import runtime,Connection
from momentum_common.config import SystemConfig
from production.security_identity import normalize_identity,source_security,artifact_key,tag_events
from production.database.readers import read_source
from production.services.labels import attach_targets
from production.services.training import train_from_sql
from production.services.live import live_cycle
from production.rf_dataset import RFSettings
from production.model_registry import ModelRegistry


@pytest.mark.parametrize("raw,expected",[("224014**","00224014**"),("01081165**","01081165**"),("585018","00585018")])
def test_variant_identity_separates_sql_key_source_and_windows_path(raw,expected):
    assert normalize_identity(raw)==expected
    assert source_security(raw)==expected.removesuffix("**")
    assert "*" not in artifact_key(raw)


@pytest.mark.parametrize("raw",["224014*","224014***","../224014**","name**"])
def test_invalid_variant_identity_is_rejected(raw):
    with pytest.raises(ValueError):
        normalize_identity(raw)


def test_variant_config_preserves_original_model_contract_and_isolates_state(system):
    original=system.enabled()[0]
    raw=deepcopy(system.raw)
    base=deepcopy(raw["securities"][0])
    variant=deepcopy(base)
    variant.update(security=original.security+"**",source_security=original.security,initial_model=None)
    variant["features"]=["pct_change_p_t_vs_p_t_minus_2","Stage_time_A","dummy_A"]
    variant["rf"]["target"]="Y_hat"
    variant["trading"]["prediction_delay_minutes"]=0
    raw["securities"]=[base,variant]
    system.path.write_text(yaml.safe_dump(raw))
    loaded=SystemConfig(system.path)
    old,new=loaded.enabled()
    assert old.raw["calculation_contract"]==original.raw["calculation_contract"]
    assert old.rf.target=="Y_hat_at_p_t_plus_2" and new.rf.target=="Y_hat"
    assert new.security==old.security+"**" and new.source_security==old.security
    assert old.raw["state_file"]!=new.raw["state_file"] and "*" not in new.raw["state_file"]
    assert new.sources["books"].source_security(new.security)==str(int(old.security))
    assert new.sources["deals"].source_security(new.security)==old.security


def test_sql_reader_uses_numeric_source_and_returns_numeric_math_rows(tmp_path):
    config,_=runtime(tmp_path)
    config.security="00662577**"
    columns=["id","time","security","price","qty","turnover","jumbo"]
    connection=Connection(columns,[(1,datetime(2026,10,29,11),"00662577",100,10,1000,0)])
    result=read_source(connection,config,"deals",datetime(2026,10,29),datetime(2026,10,30))
    assert connection.calls[-1][1][0]=="00662577"
    assert result["security_key"].tolist()==["00662577"]


def test_current_y_hat_target_does_not_depend_on_future_minutes():
    time=pd.Timestamp("2026-11-05 11:00")
    events=pd.DataFrame([dict(event_id=1,event_start=time,event_end=time+pd.Timedelta(minutes=1))])
    minutes=pd.DataFrame({"Y":[-1,-1,2],"price_1m":[100,101,102]},index=pd.date_range(time,periods=3,freq="min"))
    current=RFSettings(features=("diff1",),target="Y_hat")
    future=replace(current,target="Y_hat_at_p_t_plus_2")
    a=attach_targets(events,minutes,current)[0]
    b=attach_targets(events,minutes,future)[0]
    assert a["Y_hat"]==a["target"]==0 and b["target"]==2
    assert a["requested"] is None and a["actual"] is None
    assert attach_targets(events,minutes.iloc[:2],current)[0]["target"]==0


def test_starred_writers_cannot_create_or_modify_outliers(repository):
    now=datetime(2026,11,5,18)
    base=repository.config.security
    with repository.transaction():
        repository.save_event(dict(event(),security_key=base),now,"base")
    repository.config.security=base+"**"
    with pytest.raises(ValueError,match="source owner"):
        with repository.transaction():
            repository.save_event(dict(event(),security_key=base+"**"),now,"star")
    with pytest.raises(ValueError,match="canonical source owner"):
        repository.update_labels([],now)
    rows=repository.connection.database.execute("SELECT security_key,Y_agg,Y_hat FROM outliers").fetchall()
    assert rows==[(base,None,None)]


def test_real_starred_sql_model_saves_safe_path_and_current_target(runtime_config):
    runtime_config.security+="**"
    runtime_config.rf=replace(runtime_config.rf,target="Y_hat")
    events=labelled_events(runtime_config)
    events["Y_hat"]=events["Y_hat_at_p_t_plus_2"]
    result=train_from_sql(MemoryRepository(events),runtime_config,date(2026,11,5),datetime(2026,11,6,18))
    assert result["activated"] and "*" not in result["model_path"]
    metadata=json.loads(Path(result["model_path"]).with_name("model_metadata.json").read_text())
    assert metadata["security"]==runtime_config.security and metadata["settings"]["target"]=="Y_hat"


def test_legacy_live_writer_rejects_starred_profiles(runtime_config):
    runtime_config.security+="**"
    with pytest.raises(ValueError,match="shared source event workflow"):
        live_cycle(MemoryRepository(),runtime_config,datetime(2026,11,5,11,1))


def test_sql_predictions_are_independent_for_base_and_starred_keys(sql_repository):
    repo=sql_repository
    event=dict(target_date=date(2026,11,5),event_id=1,event_status="CONFIRMED")
    values={"RF_prediction":0,"RF_probability_-2":.1,"RF_probability_0":.8,"RF_probability_2":.1}
    for security in ["00662577","00662577**"]:
        repo.config.security=security
        with repo.transaction():
            assert repo.save_prediction(event,1,{},values,{"model_id":security},datetime(2026,11,5,11),"test")
    assert repo.connection.database.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]==2


@pytest.mark.parametrize("variant_duplicate",[False,True])
def test_state_schema_checks_duplicates_for_only_the_selected_variant(variant_duplicate):
    from production.database.schema import schema_plan
    from production.event_features import EXPORT_COLUMNS
    class Cursor:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def execute(self,sql,parameters=()):
            if "information_schema.COLUMNS" in sql:
                self.rows=[("outliers",name) for name in EXPORT_COLUMNS if name not in {"stage_dummy_outlier_or","stage_dummy_signal_first"}]
                self.rows.append(("predictions","event_snapshot_json"))
            elif "AS duplicates" in sql:
                assert "WHERE security_key=%s" in sql and parameters==("00662577**",)
                self.rows=[(int(variant_duplicate),)]
            else:self.rows=[]
        def fetchall(self):return self.rows
        def fetchone(self):return self.rows[0]
    config=SimpleNamespace(security="00662577**",raw={"outlier_metadata_storage":"state","state_backend":"excel"},
        db=SimpleNamespace(database="bulldog"),tables={"outliers":"outliers","predictions":"predictions"},
        table=lambda name:name)
    connection=SimpleNamespace(cursor=Cursor,rollback=lambda:None)
    if variant_duplicate:
        with pytest.raises(ValueError,match="duplicates"):
            schema_plan(connection,config)
    else:
        assert schema_plan(connection,config)==[]


def test_event_from_another_source_cannot_be_tagged_as_this_variant():
    with pytest.raises(ValueError,match="does not match"):
        tag_events([{"security_key":"00662577"}],"00224014**")

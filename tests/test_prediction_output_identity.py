"""Normalized SQL keys preserve two independent model forecasts and old history."""
from datetime import date,datetime
from types import SimpleNamespace
import json

import pytest

from test_live_once_per_event import sql_repository
from test_state_events import repository,event
from production.database.prediction_jobs import PredictionJobs

DAY=date(2026,11,5)
NOW=datetime(2026,11,5,11)
VALUES={'RF_prediction':2,'RF_probability_-2':.1,'RF_probability_0':.2,'RF_probability_2':.7}
EVENT={'target_date':DAY,'event_id':7,'security_key':'00662577**'}


def save(repo,identity,model,revision=1):
    repo.config.security=identity
    with repo.transaction():
        return repo.save_prediction(EVENT,revision,{},VALUES,{'model_id':model},NOW,'test')


def test_output_key_and_snapshot_are_canonical_but_model_identity_is_preserved(sql_repository):
    repo=sql_repository
    assert save(repo,'00662577**','star-model')
    row=repo.connection.database.execute('SELECT security_key,no_2_minutes,model_id,event_snapshot_json FROM predictions').fetchone()
    snapshot=json.loads(row[3])
    assert row[:3]==('00662577',1,'star-model')
    assert snapshot['security_key']=='00662577'
    assert snapshot['model_security_key']=='00662577**'
    assert snapshot['no_2_minutes']==1
    assert repo.config.security=='00662577**' and EVENT['security_key']=='00662577**'


def test_immediate_forecast_does_not_block_original_or_repeat_after_model_change(sql_repository):
    repo=sql_repository
    assert save(repo,'00662577**','star-model')
    repo.config.security='00662577'
    assert not repo.has_prediction(EVENT)
    assert save(repo,'00662577','original-model')
    assert not save(repo,'00662577**','new-star-model',revision=9)
    assert not save(repo,'00662577','new-original-model',revision=9)
    rows=repo.connection.database.execute('SELECT security_key,no_2_minutes FROM predictions ORDER BY no_2_minutes').fetchall()
    assert rows==[('00662577',0),('00662577',1)]


@pytest.mark.parametrize('legacy_flag',[0,1])
def test_existing_starred_prediction_prevents_duplicate_without_blocking_original(sql_repository,legacy_flag):
    repo=sql_repository
    repo.connection.database.execute('INSERT INTO predictions (security_key,target_date,event_id,event_revision,model_id,no_2_minutes) VALUES (?,?,?,?,?,?)',('00662577**',DAY.isoformat(),7,1,'legacy-star',legacy_flag))
    repo.connection.commit()
    repo.config.security='00662577**'
    assert repo.has_prediction(EVENT)
    assert not save(repo,'00662577**','new-star')
    assert save(repo,'00662577','original')
    rows=repo.connection.database.execute('SELECT security_key,no_2_minutes FROM predictions ORDER BY prediction_id').fetchall()
    assert rows==[('00662577**',legacy_flag),('00662577',0)]


def test_recovery_reads_only_this_variant_across_old_and_new_output_forms(sql_repository):
    repo=sql_repository
    for identity,flag,model,key in [('00662577**',0,'legacy',1),('00662577',1,'normalized',2),('00662577',0,'original',3)]:
        repo.connection.database.execute('INSERT INTO predictions (security_key,target_date,event_id,event_revision,model_id,no_2_minutes,event_snapshot_json) VALUES (?,?,?,?,?,?,?)',(identity,DAY.isoformat(),key,1,model,flag,json.dumps({'id':key})))
    repo.connection.commit()
    repo.config.db=SimpleNamespace(database='main')
    repo.config.security='00662577**'
    rows=PredictionJobs(repo.connection,repo.config).snapshots(repo.config,DAY)
    assert [json.loads(snapshot)['id'] for _,snapshot in rows]==[1,2]


def test_legacy_unique_index_collision_is_reported_instead_of_false_success(sql_repository):
    repo=sql_repository
    assert save(repo,'00662577','same-model-id')
    with pytest.raises(ValueError,match='unique index rejected'):
        save(repo,'00662577**','same-model-id')
    assert repo.connection.database.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]==1


def test_cancelling_original_does_not_retract_normalized_starred_forecast(repository):
    repo=repository
    with repo.transaction():
        repo.save_event(dict(event(),event_status='CONFIRMED'),NOW,'test')
        for flag in [0,1]:
            repo.connection.database.execute('INSERT INTO predictions (security_key,target_date,event_id,status,no_2_minutes) VALUES (?,?,?,?,?)',('00662577',DAY.isoformat(),1000660,'ACTIVE',flag))
    with repo.transaction():
        repo.cancel_missing(DAY,[])
    rows=repo.connection.database.execute('SELECT no_2_minutes,status FROM predictions ORDER BY no_2_minutes').fetchall()
    assert rows==[(0,'RETRACTED'),(1,'ACTIVE')]



def test_training_audit_counts_normalized_predictions_for_star_only_selection(sql_repository,monkeypatch):
    from contextlib import contextmanager
    import training.repair_runner as module
    repo=sql_repository
    assert save(repo,'00662577**','star-model')
    assert save(repo,'00662577','original-model')
    @contextmanager
    def connect(*args):
        yield repo.connection
    monkeypatch.setattr(module,'connect_mysql',connect)
    selected=SimpleNamespace(security='00662577**',db=None,table=repo.config.table)
    system=SimpleNamespace(enabled=lambda:[selected])
    result=module.prediction_counts(system,DAY)
    assert result['rows']==1

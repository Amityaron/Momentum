"""Single unstarred immediate model and explicit no-wait SQL identity."""
from dataclasses import replace
from datetime import datetime
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from test_sql_prediction_jobs import live,runtime_config
from test_live_once_per_event import event
from production.database.prediction_identity import prediction_flag,prediction_scope
from trading.job_cycle import dispatch_sql_events


def make_immediate(live):
    stock=live.original
    stock.raw.update(prediction_delay_minutes=0,prediction_sql_flag=1)
    stock.rf=replace(stock.rf,target='Y_hat',features=('diff1',))
    live.ready[stock.security]=(object(),dict(model_id='immediate-base',security=stock.security),stock.rf)
    live.connection.database.create_function('JSON_UNQUOTE',1,lambda value:json.loads(value) if value and value.startswith('"') else value)
    return stock


def run(live,now):
    stock=live.original
    return dispatch_sql_events(live.source,stock,[stock],live.repositories,live.ready,live.jobs,
        pd.DataFrame(),[event(stock)],now,'sql-session',lambda *args:pytest.fail(str(args)))


def test_unstarred_immediate_predicts_before_any_job_insert(live):
    stock=make_immediate(live)
    first=run(live,datetime(2026,11,5,11,1))
    assert first['predictions']==1
    assert live.connection.database.execute('SELECT security_key,no_2_minutes,model_id FROM predictions').fetchall()==[(stock.security,1,'immediate-base')]
    assert live.connection.database.execute('SELECT COUNT(*) FROM jobs').fetchone()[0]==0
    assert not any('INSERT INTO `main`.`jobs`' in sql for sql in live.connection.calls)
    run(live,datetime(2026,11,5,11,2))
    assert live.connection.database.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]==1
    assert live.connection.database.execute('SELECT COUNT(*) FROM outliers').fetchone()[0]==1


def test_removed_star_history_does_not_count_as_the_original_prediction(live):
    stock=make_immediate(live)
    with live.source.transaction():
        live.source.save_event(event(stock),datetime(2026,11,5,11,1),'test')
        live.connection.database.execute('INSERT INTO predictions (security_key,target_date,event_id,no_2_minutes,model_id,event_snapshot_json) VALUES (?,?,?,?,?,?)',
            (stock.security,'2026-11-05',1000660,1,'old-star',json.dumps({'model_security_key':stock.security+'**'})))
    assert not live.repositories[stock.security].has_prediction(event(stock))
    run(live,datetime(2026,11,5,11,1))
    assert live.connection.database.execute('SELECT model_id FROM predictions ORDER BY prediction_id').fetchall()==[('old-star',),('immediate-base',)]
    assert live.repositories[stock.security].has_prediction(event(stock))


def test_flag_override_is_profile_specific():
    config=SimpleNamespace(security='01156926',raw={'prediction_sql_flag':1})
    assert prediction_flag(config)==1
    assert prediction_flag('01156926')==0
    assert prediction_flag('00224014')==0
    assert prediction_flag('00224014**')==1
    scope,args=prediction_scope(config)
    assert 'model_security_key' in scope and args==('01156926','01156926')

"""Timing diagnostics preserve results and stop without stopping Trading."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import json
import pytest
import trading.latency as latency
from test_sql_prediction_jobs import live,runtime_config


class Log:
    def __init__(self,path):self.directory=path;self.run_id='test';self.events=[]
    def emit(self,*args,**kwargs):self.events.append((args,kwargs))


def worker(path):return SimpleNamespace(log=Log(path),owner=SimpleNamespace(security='01104488'))


def test_cycle_preserves_result_redacts_secrets_and_correlates(tmp_path,monkeypatch):
    monkeypatch.setenv('TEST_PASSWORD','secret-value')
    w=worker(tmp_path)
    @latency.traced_cycle
    def cycle(self):
        latency.record('DETAIL',note='secret-value')
        with latency.span('WORK'):pass
        return {'status':'COMPLETED'}
    assert cycle(w)=={'status':'COMPLETED'}
    text=(tmp_path/'latency_test.jsonl').read_text(encoding='utf-8')
    assert 'secret-value' not in text
    record=json.loads(text)
    assert record['security']=='01104488'
    assert [r['action'] for r in record['records']]==['CYCLE_START','DETAIL','WORK_START','WORK_END','CYCLE_RESULT','CYCLE_END']
    assert latency.CURRENT.get() is None
    w.log._latency_handler.close()


def test_capture_stops_once_and_application_keeps_working(tmp_path,monkeypatch):
    now=[100.]
    monkeypatch.setattr(latency,'perf_counter',lambda:now[0])
    w=worker(tmp_path)
    @latency.traced_cycle
    def cycle(self):return 42
    assert cycle(w)==42
    now[0]+=901
    assert cycle(w)==42
    assert cycle(w)==42
    assert len((tmp_path/'latency_test.jsonl').read_text(encoding='utf-8').splitlines())==1
    assert sum(args[0]=='LATENCY_CAPTURE_FINISHED' for args,_ in w.log.events)==1
    w.log._latency_handler.close()


def test_exceptions_are_not_swallowed(tmp_path):
    w=worker(tmp_path)
    @latency.traced_cycle
    def cycle(self):raise ValueError('failure')
    with pytest.raises(ValueError,match='failure'):cycle(w)
    rows=json.loads((tmp_path/'latency_test.jsonl').read_text(encoding='utf-8'))['records']
    assert any(r['action']=='CYCLE_ERROR' for r in rows)
    assert latency.CURRENT.get() is None
    w.log._latency_handler.close()


def test_connection_uses_resource_returned_by_context_manager(tmp_path):
    calls=[]
    connection=SimpleNamespace(commit=lambda:calls.append('commit'))
    @contextmanager
    def factory():
        calls.append('enter')
        yield connection
        calls.append('exit')
    token=latency.CURRENT.set({'records':[],'started':latency.perf_counter()})
    try:
        with latency.traced_connection(factory) as proxy:proxy.commit()
        assert calls==['enter','commit','exit']
    finally:latency.CURRENT.reset(token)


def test_query_parameters_are_never_logged():
    cursor=SimpleNamespace(execute=lambda q,p:7)
    trace={'records':[],'started':latency.perf_counter()}
    token=latency.CURRENT.set(trace)
    try:
        assert latency.CursorProxy(cursor).execute('SELECT %s',('sensitive',))==7
        assert 'sensitive' not in json.dumps(trace)
    finally:latency.CURRENT.reset(token)


def test_without_real_logger_does_not_change_fake_worker():
    @latency.traced_cycle
    def cycle(self):return 'same'
    assert cycle(SimpleNamespace(log=SimpleNamespace()))=='same'


def test_instrumented_sql_publication_commits_same_prediction(live):
    from datetime import datetime
    import pandas as pd
    from production.realtime.live_events import TRACKING_SLOT,select_live_events
    from trading.job_cycle import dispatch_sql_events
    stock=live.original
    now=datetime(2026,11,5,11,0,10)
    live.source.memory[TRACKING_SLOT]=select_live_events(None,[],stock,
        datetime(2026,11,5,10,59),datetime(2026,11,5,10,59),'trace').state
    connection=latency.ConnectionProxy(live.connection)
    for repository in [live.source,*live.repositories.values(),live.jobs]:
        repository.connection=connection
    event=dict(security_key=stock.security,target_date=pd.Timestamp('2026-11-05'),
        event_id=1000660,event_start=pd.Timestamp('2026-11-05 10:59'),
        event_end=pd.Timestamp('2026-11-05 11:00'),event_volume_time=pd.Timestamp('2026-11-05 11:00'),
        event_confirm_time=pd.Timestamp('2026-11-05 10:59'),event_status='CONFIRMED',diff1=-3.)
    trace={'records':[],'started':latency.perf_counter()}
    token=latency.CURRENT.set(trace)
    try:
        result=dispatch_sql_events(live.source,stock,[live.original,live.star],live.repositories,
            live.ready,live.jobs,pd.DataFrame(),[event],now,'trace',lambda *args:pytest.fail(str(args)))
        assert result['predictions']==1
        actions=[r['action'] for r in trace['records']]
        assert 'OUTLIER_COMMITTED' in actions
        assert 'RF_INFERENCE_END' in actions
        assert 'PREDICTION_COMMITTED' in actions
        assert 'SQL_COMMIT_END' in actions
        assert actions.index('OUTLIER_COMMITTED')<actions.index('PREDICTION_COMMITTED')
    finally:latency.CURRENT.reset(token)


def test_evidence_deltas_include_new_changed_and_removed_ids():
    import pandas as pd
    from trading.latency_evidence import evidence
    from test_event_clock import example,config
    source,minutes,event,thresholds,settings=example()
    w=SimpleNamespace(cache=SimpleNamespace(last_query={}))
    trace={'records':[],'started':latency.perf_counter()}
    token=latency.CURRENT.set(trace)
    def capture(frame):
        evidence(w,{'deals':frame},minutes,[event],config(),pd.Timestamp('2026-11-23 10:23'))
        assert not [r for r in trace['records'] if r['action']=='EVIDENCE_ERROR']
        return [r for r in trace['records'] if r['action']=='DEAL_INPUT_DELTA'][-1]
    try:
        assert len(capture(source)['changed_rows'])==4
        changed=source.copy()
        changed.loc[0,'qty']+=1
        extra=changed.iloc[[-1]].copy()
        extra['source_id_key']='5'
        changed=pd.concat([changed,extra],ignore_index=True)
        assert len(capture(changed)['changed_rows'])==2
        assert capture(changed)['changed_rows']==[]
        result=capture(changed.loc[changed.source_id_key.ne('2')])
        assert result['removed_ids']==['2']
    finally:latency.CURRENT.reset(token)

"""Shared SQL event ownership with independent model timing and failure recovery."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import date, datetime
import json
from pathlib import Path

import pandas as pd
import pytest

from test_two_projects import system
from test_training_session import session_system
from test_runtime import runtime_config, MemoryRepository, labelled_events
from test_state_events import repository, event
from test_live_once_per_event import sql_repository, event as live_event
from momentum_common.event_sources import event_groups, preparation_config
from production.database.repositories import RuntimeRepository
from production.realtime.live_events import TRACKING_SLOT, select_live_events
from production.services.labels import complete_day_labels
from production.services.training import train_from_sql
from trading.shared_cycle import dispatch_events


def test_profiles_use_canonical_events_and_separate_model_state(system):
    groups = event_groups(system)
    assert len(groups)==6
    for owner, profiles in groups:
        assert not owner.security.endswith('**')
        assert len(profiles)==(1 if owner.security=="01156926" else 2)
        assert all(stock.event_config is owner for stock in profiles)
        assert len({stock.raw['state_file'] for stock in profiles})==len(profiles)
        assert set(owner.rf.features)==set().union(*(set(stock.rf.features) for stock in profiles))
        variant=next((stock for stock in profiles if stock.security.endswith('**')),profiles[0])
        preparation=preparation_config(variant)
        assert preparation.security==owner.security
        assert preparation.training==variant.training
        assert preparation.rf.target=='Y_hat_at_p_t_plus_2'


def test_star_reads_and_labels_source_rows_without_erasing_forward_target(repository,monkeypatch):
    owner=repository.config
    owner.raw['shared_outliers']=True
    owner.rf=replace(owner.rf,target='Y_hat_at_p_t_plus_2')
    with repository.transaction():
        repository.save_event(event(),datetime(2026,11,5,18),'live')
    variant=deepcopy(owner)
    variant.security+='**'
    variant.rf=replace(owner.rf,target='Y_hat')
    variant.event_config=owner
    star=RuntimeRepository(repository.connection,variant)
    minutes=pd.DataFrame({'Y':[-1,-1,2],'price_1m':[100,101,102]},
        index=pd.date_range('2026-11-05 11:00',periods=3,freq='min'))
    monkeypatch.setattr('production.services.labels.label_deals',lambda *args:minutes)
    complete_day_labels(repository,owner,date(2026,11,5),pd.DataFrame({'x':[1]}),datetime(2026,11,5,18))
    row=star.events(date(2026,11,5),date(2026,11,6)).iloc[0]
    assert row['security_key']==owner.security
    assert row['Y_agg']==-1 and row['Y_hat']==0 and row['Y_hat_at_p_t_plus_2']==2
    assert repository.connection.database.execute('SELECT COUNT(*) FROM outliers').fetchone()[0]==1
    with pytest.raises(ValueError,match='source owner'):
        star.save_event(event(),datetime(2026,11,5,18),'wrong')
    with pytest.raises(ValueError,match='canonical source owner'):
        star.update_labels([],datetime(2026,11,5,18))


def test_star_training_uses_source_data_but_exports_its_own_model(runtime_config):
    source=runtime_config.security
    frame=labelled_events(runtime_config)
    frame['Y_hat']=[0,2,-2]*4
    runtime_config.security+='**'
    runtime_config.source_security=source
    runtime_config.raw['shared_outliers']=True
    runtime_config.rf=replace(runtime_config.rf,target='Y_hat',features=('diff1',))
    result=train_from_sql(MemoryRepository(frame),runtime_config,date(2026,11,5),datetime(2026,11,6,18))
    path=Path(result['model_path'])
    data=pd.read_csv(path.parent/'training_dataset.csv',dtype={'security_key':str})
    metadata=json.loads((path.parent/'model_metadata.json').read_text())
    assert data['security_key'].eq(runtime_config.security).all()
    assert data['Y_hat'].tolist()==frame['Y_hat'].tolist()
    assert metadata['security']==runtime_config.security
    assert metadata['provenance']['outliers_source_security']==source
    assert metadata['settings']['features']==['diff1']


def test_sql_prediction_flag_and_one_identity_per_model(sql_repository):
    repo=sql_repository
    values={'RF_prediction':0,'RF_probability_-2':.1,'RF_probability_0':.8,'RF_probability_2':.1}
    e=dict(target_date=date(2026,11,5),event_id=7)
    for key in ['00662577','00662577**']:
        repo.config.security=key
        with repo.transaction():
            assert repo.save_prediction(e,1,{},values,{'model_id':key},datetime(2026,11,5,11),'test')
        with repo.transaction():
            assert not repo.save_prediction(e,2,{},values,{'model_id':'new'},datetime(2026,11,5,11),'test')
    rows=repo.connection.database.execute('SELECT security_key,no_2_minutes FROM predictions ORDER BY security_key').fetchall()
    assert rows==[('00662577',0),('00662577',1)]


class Consumer(MemoryRepository):
    def __init__(self,source,stock):
        super().__init__()
        self.source,self.stock,self.fail=source,stock,False

    def lock_source_event(self,event):
        assert event['event_id'] in self.source.saved_events

    def has_prediction(self,event):
        return any(row[0]==event['event_id'] for row in self.predictions)

    def save_event(self,*args):
        pytest.fail('Consumers must never write Outliers')

    def save_prediction(self,*args):
        if self.fail:
            raise RuntimeError('Prediction SQL failed')
        return super().save_prediction(*args)


@pytest.fixture
def shared(runtime_config,monkeypatch):
    import trading.shared_cycle as module
    owner=runtime_config
    owner.raw["prediction_delay_minutes"]=2
    owner.source_security=owner.security
    original=deepcopy(owner)
    original.raw['prediction_delay_minutes']=2
    star=deepcopy(owner)
    star.security+='**'
    star.raw['prediction_delay_minutes']=0
    star.rf=replace(star.rf,target='Y_hat',features=('diff1',))
    source=MemoryRepository()
    session='shared-session'
    source.states[TRACKING_SLOT]=select_live_events(None,[],owner,datetime(2026,11,5,10,59),datetime(2026,11,5,10,59),session).state
    repositories={stock.security:Consumer(source,stock) for stock in [original,star]}
    ready={stock.security:(object(),{'model_id':stock.security},stock.rf) for stock in [original,star]}
    monkeypatch.setattr(module,'predict_rf',lambda *args:pd.DataFrame({'RF_prediction':[2],
        'RF_probability_-2':[.1],'RF_probability_0':[.2],'RF_probability_2':[.7]}))
    monkeypatch.setattr(module,'refresh_prediction_prices',lambda event,*args:dict(event,price_refreshed=True))
    errors=[]
    def cycle(now,session_override=None):
        return dispatch_events(source,owner,[original,star],repositories,ready,pd.DataFrame(),
            [live_event(owner)],now,session_override or session,lambda stock,exc:errors.append((stock.security,str(exc))))
    return source,original,star,repositories,ready,cycle,errors


def test_one_source_event_two_timed_predictions_and_restart_deduplication(shared):
    source,original,star,repositories,ready,cycle,errors=shared
    result=cycle(datetime(2026,11,5,11,1))
    assert len(source.saved_events)==1 and result['changed']==1
    assert len(repositories[star.security].predictions)==1
    assert not repositories[original.security].predictions
    result=cycle(datetime(2026,11,5,11,3),'restart')
    assert len(repositories[original.security].predictions)==1
    assert len(repositories[star.security].predictions)==1
    cycle(datetime(2026,11,5,11,4),'restart')
    assert sum(len(r.predictions) for r in repositories.values())==2
    assert len(source.saved_events)==1 and not errors
    assert source.states[TRACKING_SLOT]['tracked']['1000660']['phase']=='PUBLISHED'


def test_one_prediction_failure_preserves_event_and_other_model_and_retries(shared):
    source,original,star,repositories,ready,cycle,errors=shared
    repositories[star.security].fail=True
    cycle(datetime(2026,11,5,11,3))
    assert len(source.saved_events)==1
    assert len(repositories[original.security].predictions)==1
    assert not repositories[star.security].predictions
    assert errors and errors[0][0]==star.security
    repositories[star.security].fail=False
    cycle(datetime(2026,11,5,11,4),'restart')
    assert sum(len(r.predictions) for r in repositories.values())==2


def test_missing_original_model_does_not_block_source_or_star_prediction(shared):
    source,original,star,repositories,ready,cycle,errors=shared
    del ready[original.security]
    cycle(datetime(2026,11,5,11,1))
    assert len(source.saved_events)==1
    assert len(repositories[star.security].predictions)==1
    assert not repositories[original.security].predictions


def test_startup_ignores_past_candidates_without_creating_source_rows(shared):
    source,original,star,repositories,ready,cycle,errors=shared
    source.states.clear()
    result=cycle(datetime(2026,11,5,11,1))
    assert result['status']=='INITIALIZED' and result['ignored_historical_events']==1
    assert not source.saved_events and not any(r.predictions for r in repositories.values())



def test_worker_reads_and_computes_once_even_when_original_model_is_missing(shared,monkeypatch):
    from types import SimpleNamespace
    import trading.shared_service as module
    source,original,star,repositories,ready,cycle,errors=shared
    owner=deepcopy(original)
    owner.raw['prediction_delay_minutes']=2
    source_rows=pd.DataFrame({'source_id_key':['1'], 'created_at':pd.to_datetime(['2026-11-05 11:00'])})
    reads,computations=[],[]
    class Cache:
        last_query={'full_refresh':True}
        def __init__(self,**kwargs): pass
        def read(self,*args):
            reads.append(1)
            return {'books':source_rows,'deals':source_rows}
    @contextmanager
    def connect(*args):
        yield source.connection
    def repository(connection,stock):
        return source if stock is owner else repositories[stock.security]
    def model(repo,stock):
        if stock is original:
            raise ValueError('No trained model is configured')
        return ready[stock.security]
    def compute(*args):
        computations.append(1)
        return pd.DataFrame(),[live_event(owner)]
    monkeypatch.setattr(module,'connect_mysql',connect)
    monkeypatch.setattr(module,'RuntimeRepository',repository)
    monkeypatch.setattr(module,'ready_model',model)
    monkeypatch.setattr(module,'SnapshotCache',Cache)
    monkeypatch.setattr(module.CachedSnapshotProcessor,'calculate',compute)
    log=SimpleNamespace(emit=lambda *args,**kwargs:None,failure=lambda *args,**kwargs:None)
    worker=module.SourceWorker(owner,[original,star],log)
    source.states[TRACKING_SLOT]=select_live_events(None,[],owner,datetime(2026,11,5,10,59),
        datetime(2026,11,5,10,59),worker.tracking_session).state
    result=worker.cycle(asof=datetime(2026,11,5,11,1))
    assert len(reads)==len(computations)==1
    assert len(source.saved_events)==1
    assert len(repositories[star.security].predictions)==1
    assert next(row for row in result['profiles'] if row['security']==original.security)['status']=='SKIPPED'


def test_source_write_failure_never_creates_orphan_forecasts(shared,monkeypatch):
    source,original,star,repositories,ready,cycle,errors=shared
    def fail(*args):
        raise RuntimeError('Source SQL failed')
    monkeypatch.setattr(source,'save_event',fail)
    with pytest.raises(RuntimeError,match='Source SQL failed'):
        cycle(datetime(2026,11,5,11,1))
    assert not source.saved_events
    assert not any(repo.predictions for repo in repositories.values())


def test_shared_owner_enriches_price_fields_after_immediate_star_forecast(shared):
    source,original,star,repositories,ready,cycle,errors=shared
    del ready[original.security]
    cycle(datetime(2026,11,5,11,1))
    assert not source.saved_events[1000660][1].get('price_refreshed')
    cycle(datetime(2026,11,5,11,3))
    assert source.saved_events[1000660][1]['price_refreshed']
    assert len(repositories[star.security].predictions)==1
    assert source.states[TRACKING_SLOT]['tracked']['1000660']['phase']=='PUBLISHED'



@pytest.mark.parametrize('mode',['sql','bootstrap'])
def test_variant_runner_prepares_source_and_trains_profile(monkeypatch,session_system,mode):
    from test_training_session import prepare_runner
    runner,stock,log,events,locks,days,activation=prepare_runner(monkeypatch,session_system)
    physical=stock.security
    stock.security+='**'
    stock.source_security=physical
    stock.rf=replace(stock.rf,target='Y_hat',features=('diff1',))
    stock.training.update(mode=mode,allow_during_market=True)
    seen=[]
    def prepare(repository,config,*args):
        assert config.security==physical and config.rf.target=='Y_hat_at_p_t_plus_2'
        seen.append(config.security)
        return {'preparation_signature':'ready','eligible_dates':[]}
    def labels(repository,config,*args):
        assert config.security==physical
        seen.append(config.security)
        return []
    def train(repository,config,*args,**kwargs):
        assert config is stock and config.security.endswith('**')
        return dict(model_path='star-model.joblib',model_id='star-model')
    monkeypatch.setattr(runner,'bootstrap',prepare)
    monkeypatch.setattr(runner,'complete_sql_labels',labels)
    def daily_labels(repository,config,*args):
        labels(repository,config)
        return dict(events=0,labelled=0,missing_targets=0)
    monkeypatch.setattr(runner,'complete_day_labels',daily_labels)
    monkeypatch.setattr(runner,'train_from_sql',train)
    result=runner.run_stock(session_system,stock,log)
    assert result['status']=='MODEL_PUBLISHED' and seen
    assert activation==['star-model.joblib']



def test_missing_feature_in_one_profile_does_not_block_the_other(shared):
    source,original,star,repositories,ready,cycle,errors=shared
    model,metadata,settings=ready[star.security]
    ready[star.security]=(model,metadata,replace(settings,features=('unavailable_column',)))
    result=cycle(datetime(2026,11,5,11,3))
    assert len(repositories[original.security].predictions)==1
    assert not repositories[star.security].predictions
    assert errors and 'not calculated' in errors[0][1]
    assert len(source.saved_events)==1


def test_detector_uses_core_columns_without_changing_model_feature_choices(system):
    from momentum_common.event_sources import detection_config
    owner,profiles=event_groups(system)[0]
    selected=owner.rf.features
    detector=detection_config(owner)
    from production.realtime.price_features import PRICE_FEATURES
    assert set(detector.rf.features)=={'diff1',*PRICE_FEATURES}
    assert owner.rf.features==selected
    assert detector.rf.forward_minutes==owner.rf.forward_minutes
    assert detector.calculations==owner.calculations



def test_canonical_detector_enriches_past_price_at_first_confirmation(shared):
    from momentum_common.event_sources import detection_config
    from production.realtime.price_features import add_price_features
    source,original,star,repositories,ready,cycle,errors=shared
    detector=detection_config(original)
    minutes=pd.DataFrame({'price_1m':[100.,101.,102.]},
        index=pd.date_range('2026-11-05 10:59',periods=3,freq='min'))
    enriched=add_price_features([live_event(original)],minutes,detector,datetime(2026,11,5,11,1))[0]
    assert pd.notna(enriched['pct_change_p_t_vs_p_t_minus_2'])
    assert pd.isna(enriched['pct_change_p_t_plus_2_vs_p_t'])
    assert pd.isna(enriched['pct_change_p_t_plus_2_vs_p_t_minus_2'])
    assert star.raw['prediction_delay_minutes']==0


def test_failed_profile_message_is_logged_without_breaking_other_profiles(system,monkeypatch):
    from types import SimpleNamespace
    import trading.shared_service as module
    calls=[]
    class Log:
        def emit(self,code,message,**values):
            calls.append((code,message,values))
        def failure(self,*args,**kwargs):
            pytest.fail('Cycle logger must not turn a profile failure into a source failure')
        def summary(self,rows):
            self.rows=rows
    class Worker:
        def __init__(self,owner,profiles,log):
            self.owner,self.profiles=owner,profiles
        def cycle(self,**kwargs):
            return dict(security=self.owner.security,status='COMPLETED',profiles=[
                dict(security=stock.security,status='FAILED' if index==0 else 'COMPLETED',
                     message='profile-specific error' if index==0 else 'Prediction completed',
                     predictions=0 if index==0 else 1) for index,stock in enumerate(self.profiles)])
        def failure(self,*args):
            pytest.fail('Profile error message must not break its source cycle')
    monkeypatch.setattr(module,'SourceWorker',Worker)
    log=Log()
    assert module.run_shared_trading(system,log,once=True)==1
    assert len(log.rows)==len(system.enabled())
    assert sum(row.get('predictions',0) for row in log.rows)==5
    assert sum(code=='CYCLE_COMPLETED' and message=='profile-specific error' for code,message,values in calls)==6

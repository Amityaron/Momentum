"""Known quantile examples on a trading clock, causal ties and history rebuilding."""
from dataclasses import replace
from datetime import date,datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from test_book_stage import books
from test_runtime import runtime_config
from production.book_stage import (BookStageSettings,DISTANCES,THRESHOLDS,
                                    calculate_book_features,classify_book_features)
from production.realtime.book_cache import BookFeatureCache
from production.stage_clock import TradingClockSettings
from training.stage_preparation import require_stage_preparation


def features(times,values):
    frame=calculate_book_features(books(times))
    for column in DISTANCES:frame[column]=np.asarray(values,dtype=float)
    return frame


def rolling():
    return BookStageSettings(history_mode='rolling_trading')


def test_intraday_exact_left_boundary_and_current_row_exclusion():
    frame=features(['2026-11-17 12:00','2026-11-17 12:57:59','2026-11-17 12:58',
                    '2026-11-17 13:58','2026-11-17 14:57','2026-11-17 14:58'],
                   [1000,-1000,0,10,20,-1])
    row=classify_book_features(frame,rolling()).iloc[-1]
    assert row['rolling_train_rows']==3
    assert row[THRESHOLDS[0]]==pytest.approx(.4)
    assert row[THRESHOLDS[2]]==pytest.approx(5.)
    assert row['rolling_train_start']==pd.Timestamp('2026-11-17 12:58')
    assert row['stage_ready'] and row['stage']=='W'


def test_previous_day_supplies_missing_trading_minutes():
    frame=features(['2026-11-16 15:00','2026-11-16 15:39:59','2026-11-16 15:40',
                    '2026-11-16 16:00','2026-11-16 17:19','2026-11-17 10:20','2026-11-17 10:40'],
                   [1000,-1000,0,10,20,30,-1])
    row=classify_book_features(frame,rolling()).iloc[-1]
    assert row['rolling_train_rows']==4
    assert row[THRESHOLDS[0]]==pytest.approx(.6)
    assert row[THRESHOLDS[2]]==pytest.approx(7.5)
    assert row['rolling_train_start']==pd.Timestamp('2026-11-16 15:40')
    assert row['stage']=='W'


def test_friday_weekend_and_short_close():
    frame=features(['2026-11-13 11:00','2026-11-13 11:45','2026-11-13 12:00',
                    '2026-11-13 13:24','2026-11-13 13:25','2026-11-14 12:00',
                    '2026-11-15 12:00','2026-11-16 10:20','2026-11-16 10:40'],
                   [1000,0,10,20,-1000,-1000,-1000,30,-1])
    result=classify_book_features(frame,rolling())
    row=result.iloc[-1]
    assert len(result)==6
    assert row[THRESHOLDS[0]]==pytest.approx(.6)
    assert row['rolling_train_start']==pd.Timestamp('2026-11-13 11:45')


def test_tied_timestamps_never_train_on_each_other():
    frame=features(['2026-11-17 12:00','2026-11-17 12:58','2026-11-17 13:58',
                    '2026-11-17 14:57','2026-11-17 14:58','2026-11-17 14:58'],
                   [1000,0,10,20,-1000,1000])
    result=classify_book_features(frame,rolling())
    assert result.iloc[-1][THRESHOLDS[0]]==pytest.approx(.4)
    assert result.iloc[-2][THRESHOLDS[0]]==pytest.approx(.4)
    assert result.iloc[-1]['rolling_train_rows']==3
    assert result.iloc[-2]['rolling_train_rows']==3


def test_insufficient_history_is_not_ready_stage_n():
    frame=features(['2026-11-17 10:20','2026-11-17 11:00','2026-11-17 12:20'],[10,0,-1])
    result=classify_book_features(frame,rolling())
    assert not result.iloc[1]['stage_ready']
    assert result.iloc[1]['stage']=='N'
    assert pd.isna(result.iloc[1]['rolling_train_start'])
    assert result.iloc[2]['stage_ready']


def test_future_values_do_not_change_prior_stage():
    frame=features(['2026-11-17 12:00','2026-11-17 12:58','2026-11-17 13:58',
                    '2026-11-17 14:57','2026-11-17 14:58','2026-11-17 15:00'],[1,0,10,20,-1,-10000])
    prefix=classify_book_features(frame.iloc[:-1],rolling())
    complete=classify_book_features(frame,rolling()).iloc[:-1]
    assert_frame_equal(prefix,complete,check_exact=True)


def test_only_nonfinite_training_distances_are_not_ready():
    frame=features(['2026-11-17 12:00','2026-11-17 14:00'],[np.inf,0])
    result=classify_book_features(frame,rolling())
    assert not result.iloc[-1]['stage_ready']


def test_model_training_requires_new_historical_features(runtime_config):
    runtime_config.calculations['stage']['history_mode']='rolling_trading'
    runtime_config.raw['calculation_contract']='new-contract'
    repository=SimpleNamespace(get_state=lambda key:{})
    with pytest.raises(ValueError,match='STAGE_HISTORY_REBUILD_REQUIRED'):
        require_stage_preparation(repository,runtime_config)
    repository.get_state=lambda key:{'calculation_contract':'old-contract'}
    with pytest.raises(ValueError,match='STAGE_HISTORY_REBUILD_REQUIRED'):
        require_stage_preparation(repository,runtime_config)
    repository.get_state=lambda key:{'calculation_contract':'new-contract'}
    require_stage_preparation(repository,runtime_config)


def test_rolling_cache_matches_baseline_after_late_book():
    frame=books(['2026-11-16 15:00','2026-11-16 16:00','2026-11-16 17:19',
                 '2026-11-17 10:20','2026-11-17 10:40'])
    cache=BookFeatureCache()
    cache.calculate(frame,rolling())
    late=frame.iloc[[1]].copy()
    late['id']=late['source_id_key']='99'
    late['created_at']=pd.Timestamp('2026-11-16 16:30')
    late['bid_quantity_1']=7777
    updated=pd.concat([frame,late]).sort_values('created_at',kind='stable').reset_index(drop=True)
    expected=classify_book_features(calculate_book_features(updated),rolling())
    actual=cache.calculate(updated,rolling())
    assert_frame_equal(expected,actual,check_exact=True)
    assert cache.stats['recomputed_rows']==1


@pytest.mark.parametrize('options',[{'rolling_minutes':0},{'rolling_minutes':True},{'history_mode':'unknown'}])
def test_invalid_rolling_settings(options):
    with pytest.raises(ValueError):BookStageSettings(**options)


def test_rolling_bootstrap_preserves_ids_and_excludes_old_rows(tmp_path,monkeypatch,live):
    import training.bootstrap as module
    import training.coverage as coverage_module
    from test_live_once_per_event import event
    owner=live.original
    owner.calculations['stage']['history_mode']='rolling_trading'
    owner.raw['calculation_contract']='rolling-test'
    owner.warmup_days=0
    owner.training_window=lambda:(date(2026,11,5),date(2026,11,7))
    first=dict(event(owner),event_id=17)
    abandoned=dict(first,event_id=18,event_volume_time=pd.Timestamp('2026-11-05 11:03'),
                   event_confirm_time=pd.Timestamp('2026-11-05 11:04'))
    empty_day=dict(first,event_id=19,target_date=pd.Timestamp('2026-11-06'),
                   event_start=pd.Timestamp('2026-11-06 11:00'),event_end=pd.Timestamp('2026-11-06 11:01'),
                   event_volume_time=pd.Timestamp('2026-11-06 11:00'),event_confirm_time=pd.Timestamp('2026-11-06 11:01'))
    with live.source.transaction():
        for row in [first,abandoned,empty_day]:live.source.save_event(row,datetime(2026,11,5,18),'old')
    generated=pd.DataFrame([dict(first,event_id=1)])
    minutes=pd.DataFrame({'Y':[2,2]},index=pd.to_datetime(['2026-11-05 11:00','2026-11-06 11:00']))
    coverage=pd.DataFrame({'date':['2026-11-05','2026-11-06']})
    monkeypatch.setattr(module,'HistoryReader',lambda *args:SimpleNamespace(read=lambda *args:({},coverage,[])))
    monkeypatch.setattr(module,'validate_coverage',lambda *args:coverage.iloc[:0])
    monkeypatch.setattr(module,'calculate_history',lambda *args,**kwargs:(minutes,generated,pd.DataFrame(),pd.DataFrame()))
    monkeypatch.setattr(module,'preparation_signature',lambda *args:'test')
    monkeypatch.setattr(coverage_module,'save_coverage_report',lambda *args,**kwargs:None)
    monkeypatch.setattr(module,'attach_targets',lambda frame,*args:[dict(target_date=date(2026,11,5),event_id=int(frame.iloc[0]['event_id']),Y=2,Y_hat=2,target=2,requested=None,actual=None,status='COMPLETE')])
    result=module.bootstrap(live.source,owner,tmp_path,datetime(2026,11,7,18),lambda *args,**kwargs:None)
    assert result['calculation_contract']=='rolling-test'
    assert pd.read_csv(tmp_path/'outliers.csv')['event_id'].tolist()==[17]
    assert live.connection.database.execute('SELECT event_id,Y_agg FROM outliers ORDER BY event_id').fetchall()==[(17,2),(18,None),(19,None)]
    assert live.connection.database.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]==0


from test_sql_prediction_jobs import live


@pytest.mark.parametrize('distances,expected',[
    ((-1,-1,100,100),'W'),((-1,10,0,6),'B'),((10,-1,6,0),'A'),((.4,.4,5,5),'N')])
def test_rolling_stage_preserves_strict_priority(distances,expected):
    frame=features(['2026-11-17 12:00','2026-11-17 12:58','2026-11-17 13:58',
                    '2026-11-17 14:57','2026-11-17 14:58'],[1000,0,10,20,0])
    for column,value in zip(DISTANCES,distances):frame.loc[4,column]=value
    row=classify_book_features(frame,rolling()).iloc[-1]
    assert row['stage_ready'] and row['stage']==expected

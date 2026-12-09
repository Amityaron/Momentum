"""Production feature-cache invalidation, failure recovery and worker isolation."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from test_book_stage import books
from test_runtime import runtime_config
from production.book_stage import BookStageSettings, calculate_book_stage
from production.stage_matcher import calculate_stage_features
from production.realtime.book_cache import BookFeatureCache
from production.realtime.stage_cache import StageMatchCache
from production.realtime.cached_processor import CachedSnapshotProcessor


def book_rows():
    return books(('2026-01-02 10:11','2026-01-05 10:11','2026-01-06 10:11',
                  '2026-01-07 10:11','2026-01-07 10:11','2026-01-07 10:12'))


@pytest.mark.parametrize('change',['append','correction','late','remove','phase','tied_order','settings'])
def test_book_cache_matches_frozen_calculation(change):
    frame=book_rows()
    cache=BookFeatureCache()
    settings=BookStageSettings()
    cache.calculate(frame,settings)
    updated=frame.copy()
    if change in ('append','late'):
        row=updated.iloc[[-1]].copy()
        row['id']=row['source_id_key']='99'
        row['created_at']=pd.Timestamp('2026-01-07 10:13' if change=='append' else '2026-01-05 10:10:30')
        updated=pd.concat([updated,row]).sort_values('created_at',kind='stable').reset_index(drop=True)
    elif change=='correction':updated.loc[3,'bid_quantity_1']=50000
    elif change=='remove':updated=updated.drop(index=4).reset_index(drop=True)
    elif change=='phase':updated.loc[3,'trading_phase']='C'
    elif change=='tied_order':updated=updated.iloc[[0,1,2,4,3,5]].reset_index(drop=True)
    else:settings=replace(settings,history_days=2)
    expected=calculate_book_stage(updated,settings)
    actual=cache.calculate(updated,settings)
    assert_frame_equal(expected,actual,check_exact=True)
    assert expected.attrs==actual.attrs


def test_book_cache_reuses_rows_and_rejects_duplicate_ids():
    frame=book_rows()
    cache=BookFeatureCache()
    cache.calculate(frame,BookStageSettings())
    cache.calculate(frame,BookStageSettings())
    assert cache.stats['recomputed_rows']==0
    assert cache.stats['reused_rows']==len(frame)
    with pytest.raises(ValueError,match='identifiers'):
        cache.calculate(pd.concat([frame,frame.iloc[[0]]]),BookStageSettings())


def match_inputs():
    frame=book_rows()
    frame['total_volume']=1000
    classified=calculate_book_stage(frame)
    trades=pd.DataFrame(dict(created_at=pd.to_datetime(['2026-01-05 10:11','2026-01-07 10:11']),
                             turnover=[1000.,1000.],security_key=['00662577']*2,source_id_key=['90','91']))
    return trades,classified


def test_matching_cache_invalidates_changed_history_and_drops_expired_days():
    trades,classified=match_inputs()
    cache=StageMatchCache()
    cache.calculate(trades,classified)
    cache.calculate(trades,classified)
    assert cache.stats['reused_days']==2
    revised=classified.copy()
    revised.loc[revised['created_at'].dt.normalize().eq(pd.Timestamp('2026-01-05')),'stage']='A'
    expected=calculate_stage_features(trades,revised)
    actual=cache.calculate(trades,revised)
    assert_frame_equal(expected[0],actual[0],check_exact=True)
    assert_frame_equal(expected[1],actual[1],check_exact=True)
    assert cache.stats==dict(reused_days=1,recomputed_days=1)
    cache.calculate(trades.iloc[[1]],revised)
    assert set(cache.days)=={pd.Timestamp('2026-01-07')}


def test_matching_cache_invalidates_corrected_trade():
    trades,classified=match_inputs()
    cache=StageMatchCache()
    cache.calculate(trades,classified)
    trades.loc[1,'turnover']=2000
    expected=calculate_stage_features(trades,classified)
    actual=cache.calculate(trades,classified)
    assert_frame_equal(expected[0],actual[0],check_exact=True)
    assert cache.stats==dict(reused_days=1,recomputed_days=1)


def test_processor_falls_back_and_discards_failed_cache(runtime_config,monkeypatch):
    import production.realtime.cached_processor as module
    cache=CachedSnapshotProcessor()
    cache.books.features=pd.DataFrame({'bad':[1]})
    monkeypatch.setattr(cache,'snapshot_minutes',lambda *args:(_ for _ in ()).throw(RuntimeError('cache failed')))
    expected=(pd.DataFrame({'x':[1]}),[])
    monkeypatch.setattr(module.processor,'process_snapshot',lambda *args:expected)
    actual=cache.calculate(None,None,runtime_config,pd.Timestamp('2026-11-05 11:00'))
    assert_frame_equal(actual[0],expected[0])
    assert actual[1] is expected[1]
    assert cache.stats['fallback']
    assert cache.stats['fallback_reason']=='RuntimeError'
    assert cache.books.features is None and not cache.matcher.days


def test_failed_baseline_remains_a_failure(runtime_config,monkeypatch):
    import production.realtime.cached_processor as module
    cache=CachedSnapshotProcessor()
    def fail(*args):raise ValueError('source invalid')
    monkeypatch.setattr(cache,'snapshot_minutes',fail)
    monkeypatch.setattr(module.processor,'process_snapshot',fail)
    with pytest.raises(ValueError,match='source invalid'):
        cache.calculate(None,None,runtime_config,pd.Timestamp('2026-11-05 11:00'))


def test_processor_resets_for_backward_time_new_day_or_config(runtime_config,monkeypatch):
    import production.realtime.cached_processor as module
    cache=CachedSnapshotProcessor()
    monkeypatch.setattr(cache,'snapshot_minutes',lambda *args:pd.DataFrame())
    monkeypatch.setattr(module.processor,'provisional_events',lambda *args:[])
    monkeypatch.setattr(module.processor,'add_price_features',lambda events,*args:events)
    cache.calculate(None,None,runtime_config,pd.Timestamp('2026-11-05 11:00'))
    assert cache.stats['reset']
    cache.calculate(None,None,runtime_config,pd.Timestamp('2026-11-05 11:01'))
    assert not cache.stats['reset']
    cache.calculate(None,None,runtime_config,pd.Timestamp('2026-11-05 10:59'))
    assert cache.stats['reset']
    cache.calculate(None,None,runtime_config,pd.Timestamp('2026-11-06 11:00'))
    assert cache.stats['reset']
    runtime_config.schedule['open']='10:21'
    cache.calculate(None,None,runtime_config,pd.Timestamp('2026-11-06 11:01'))
    assert cache.stats['reset']


def test_workers_do_not_share_processing_cache(runtime_config):
    from trading.shared_service import SourceWorker
    first=SourceWorker(deepcopy(runtime_config),[deepcopy(runtime_config)],SimpleNamespace())
    second=SourceWorker(deepcopy(runtime_config),[deepcopy(runtime_config)],SimpleNamespace())
    assert first.processor is not second.processor
    assert first.processor.books is not second.processor.books
    assert first.processor.matcher.days is not second.processor.matcher.days

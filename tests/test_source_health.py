"""Detect missing current-day sources without issuing another SQL query."""
from datetime import datetime
from types import SimpleNamespace
from copy import deepcopy
from contextlib import contextmanager

import pandas as pd
import pytest

from trading.source_health import current_day_sources
from test_shared_outliers import shared
from test_runtime import runtime_config


def frame(*times):
    return pd.DataFrame({'created_at':pd.to_datetime(list(times))})


@pytest.mark.parametrize('books,deals,missing',[
    (frame('2026-11-18 10:30'),frame('2026-11-18 10:29'),[]),
    (frame('2026-11-17 17:00'),frame('2026-11-18 10:29'),['books']),
    (frame('2026-11-18 10:30'),frame('2026-11-17 17:00'),['deals']),
    (frame('2026-11-17 17:00'),frame('2026-11-17 17:00'),['books','deals']),
    (pd.DataFrame(),pd.DataFrame(),['books','deals']),
    (frame('2026-11-18 12:00'),frame('2026-11-18 10:29'),['books']),
])
def test_current_day_source_presence(books,deals,missing):
    health=current_day_sources(dict(books=books,deals=deals),datetime(2026,11,18,11))
    assert health['missing_sources']==missing
    assert health['target_date']=='2026-11-18'


def test_market_date_is_dynamic_and_old_data_does_not_count():
    pair=dict(books=frame('2026-11-18 16:00'),deals=frame('2026-11-18 16:00'))
    health=current_day_sources(pair,datetime(2026,11,19,11))
    assert health['missing_sources']==['books','deals']
    assert health['last_source_time']['books']=='2026-11-18T16:00:00'
    assert health['today_source_rows']==dict(books=0,deals=0)


def test_missing_sources_emit_error_and_skip_calculation_and_writes(shared,monkeypatch):
    import trading.shared_service as module
    source,original,star,repositories,ready,cycle,errors=shared
    owner=deepcopy(original)
    logs=[]
    class Cache:
        last_query={'full_refresh':False}
        def __init__(self,**kwargs):pass
        def read(self,*args):
            return dict(books=frame('2026-11-04 17:00'),deals=frame('2026-11-04 16:59'))
    @contextmanager
    def connect(*args):yield source.connection
    monkeypatch.setattr(module,'connect_mysql',connect)
    monkeypatch.setattr(module,'SnapshotCache',Cache)
    monkeypatch.setattr(module,'RuntimeRepository',lambda connection,stock:source if stock is owner else repositories[stock.security])
    monkeypatch.setattr(module,'ready_model',lambda repository,stock:ready[stock.security])
    monkeypatch.setattr(module.CachedSnapshotProcessor,'calculate',lambda *args:pytest.fail('Missing sources must stop before processing'))
    log=SimpleNamespace(emit=lambda code,message,**values:logs.append(dict(code=code,message=message,**values)),failure=lambda *args,**kwargs:None)
    worker=module.SourceWorker(owner,[original,star],log)
    result=worker.cycle(asof=datetime(2026,11,5,11))
    assert result['status']=='WAITING_FOR_TODAY_SOURCES'
    error=next(row for row in logs if row['code']=='TODAY_SOURCE_DATA_MISSING')
    assert error['level']=='ERROR' and error['security']==owner.security
    assert error['missing_sources']==['books','deals']
    assert not source.saved_events
    assert all(not repository.predictions for repository in repositories.values())

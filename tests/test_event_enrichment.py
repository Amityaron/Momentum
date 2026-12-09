"""Verify an approved event is enriched before the same cycle returns."""
from types import SimpleNamespace

import pandas as pd

from production.realtime.live_events import TRACKING_SLOT
from trading import event_enrichment


def test_confirmed_event_is_enriched_in_same_cycle(monkeypatch):
    cutoff = pd.Timestamp('2026-11-24 11:00:05')
    anchor = cutoff.floor('min')
    confirmation = anchor - pd.Timedelta(minutes=1)
    event = dict(event_id=1000660, event_volume_time=anchor,
                 event_confirm_time=confirmation, event_status='CONFIRMED')
    seen_cutoffs = []
    def detect(deals, config, now):
        seen_cutoffs.append(now)
        return pd.DataFrame(), [event]
    monkeypatch.setattr(event_enrichment, 'detect', detect)

    pair = {'deals': pd.DataFrame(), 'books': pd.DataFrame()}
    full = dict(event, Stage_time_A=4.0, event_start=confirmation, event_end=anchor)
    def enrich_selected(books, deals, minutes, config, now, events):
        assert books is pair['books'] and deals is pair['deals']
        assert now == cutoff
        assert events == [event]
        return minutes
    monkeypatch.setattr(event_enrichment, 'provisional_events', lambda *args: [full])
    monkeypatch.setattr(event_enrichment, 'add_price_features', lambda events, *args: events)
    monkeypatch.setattr(event_enrichment, 'stamp_event_ends', lambda events, *args: events)

    state = dict(session='live', date=str(cutoff.date()), seen=[],
                 tracked={}, watermark=str(anchor))
    confirmed_at = cutoff + pd.Timedelta(milliseconds=230)
    owner = SimpleNamespace(security='00585018', now=lambda: confirmed_at,
        during_market=lambda _: True, calculations={'outliers': dict(lookback_minutes=3, lookforward_minutes=3)})
    worker = SimpleNamespace(owner=owner, tracking_session='live',
                             processor=SimpleNamespace(enrich_selected=enrich_selected))
    source = SimpleNamespace(get_state={TRACKING_SLOT: state}.get)
    _, _, selected = event_enrichment.complete_event_cycle(worker, source, pair, owner, cutoff)
    assert selected.events == [dict(full, security_key=owner.security,
        event_confirm_time=confirmed_at, event_confirm_source_time=confirmation,
        event_end=confirmed_at, event_end_source_time=anchor)]
    assert seen_cutoffs == [cutoff]

def test_scoped_matching_preserves_event_minutes_and_date_wide_books(monkeypatch):
    from test_event_clock import config
    from production.realtime.cached_processor import CachedSnapshotProcessor
    from production.stage_matcher import calculate_stage_features
    from time import perf_counter

    dates = pd.date_range('2026-11-23 10:20', periods=360, freq='min', name='created_at')
    keys = list(range(len(dates)))
    books = pd.DataFrame(dict(created_at=dates, total_volume=keys, stage='A',
                              stage_ready=True, security_key='00585018', source_id_key=list(map(str, keys))))
    # A Book outside the event interval can still share its turnover key.
    books.loc[10, 'total_volume'] = 120
    deals = pd.DataFrame(dict(created_at=dates, turnover=keys, security_key='00585018',
                              jumbo=0, source_id_key=list(map(str, keys))))
    minutes = pd.DataFrame({'security_key': '00585018'}, index=dates)
    engine = CachedSnapshotProcessor()
    monkeypatch.setattr(engine, 'classify_books', lambda *_: books)
    start = perf_counter()
    full, _ = calculate_stage_features(deals, books)
    full_seconds = perf_counter() - start
    start = perf_counter()
    scoped = engine.enrich_selected(books, deals, minutes, config(), dates[-1],
        [dict(event_volume_time=dates[120], event_confirm_time=dates[123])])
    from pandas.testing import assert_frame_equal
    assert_frame_equal(full.loc[dates[120:124]], scoped.loc[dates[120:124], full.columns],
                       check_exact=True, check_freq=False)
    print(f'full={full_seconds:.3f}s scoped={perf_counter() - start:.3f}s')

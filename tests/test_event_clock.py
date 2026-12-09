"""Second-level joint crossings with unchanged minute mathematics and RF inputs."""
from dataclasses import asdict
from datetime import datetime
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

from production.minute_features import MinuteSettings, calculate_minute_features
from production.outliers import OutlierSettings
from production.realtime.event_clock import trade_prefixes, joint_signal_time, stamp_event_ends
from production.realtime.live_events import TRACKING_SLOT, select_live_events
from trading.job_cycle import dispatch_sql_events
from test_minute_features import trades
from test_sql_prediction_jobs import live, runtime_config


def config():
    values=asdict(MinuteSettings(trade_order='time_then_id'))
    minute={key:values.pop(key) for key in ['trade_order','z_score_mode','rolling_vwap_rows','rolling_vwap_min_periods']}
    return SimpleNamespace(calculations={'minute':minute,'trading_session':values,
        'outliers':asdict(OutlierSettings(min_rows_per_date=1))},
        schedule={'open':'10:20','close':'17:20','friday_close':'13:25'})


def example(forward=False):
    clock=['10:20:01','10:21:42','10:22:05','10:22:55']
    prices=[100,102,102,102]
    quantities=[1,1,6,5]
    volume,movement='10:22','10:21'
    if forward:
        clock=['10:20:01','10:21:05','10:22:10','10:22:42']
        prices=[100,100,100,102]
        quantities=[1,12,1,1]
        volume,movement='10:21','10:22'
    source=trades(['2026-11-23 '+t for t in clock],prices,quantities)
    minutes=calculate_minute_features(source,MinuteSettings(trade_order='time_then_id'))
    event=dict(event_id=1000622,event_status='CONFIRMED',
        event_volume_time=pd.Timestamp('2026-11-23 '+volume),
        event_confirm_time=pd.Timestamp('2026-11-23 '+movement),
        event_end=pd.Timestamp('2026-11-23 10:22'),diff1=-3.)
    thresholds=pd.DataFrame(dict(qty_sum_q95_2h=[10.]*len(minutes),
        diff_q_low_2h=[-100.]*len(minutes),diff_q_high_2h=[1.]*len(minutes),
        vwap_slope_q_low_2h=[-1000.]*len(minutes),vwap_slope_q_high_2h=[1000.]*len(minutes)),index=minutes.index)
    settings=OutlierSettings(min_rows_per_date=1,z_low=-1000,z_high=1000)
    return source,minutes,event,thresholds,settings


@pytest.mark.parametrize('forward,expected',[(False,'10:22:55'),(True,'10:22:42')])
def test_joint_crossing_uses_exact_trade_time(forward,expected):
    source,minutes,event,thresholds,settings=example(forward)
    prefixes=trade_prefixes(source,minutes,config(),pd.Timestamp('2026-11-23 10:23'),minutes.index[0])
    actual=joint_signal_time(event,prefixes,minutes,thresholds,settings)
    assert actual==pd.Timestamp('2026-11-23 '+expected)


def test_volume_equal_to_threshold_is_a_signal():
    source,minutes,event,thresholds,settings=example()
    source.loc[3,'qty']=4
    minutes=calculate_minute_features(source,MinuteSettings(trade_order='time_then_id'))
    prefixes=trade_prefixes(source,minutes,config(),pd.Timestamp('2026-11-23 10:23'),minutes.index[0])
    assert joint_signal_time(event,prefixes,minutes,thresholds,settings).second==55


def test_joint_crossing_never_uses_future_trade():
    source,minutes,event,thresholds,settings=example()
    prefixes=trade_prefixes(source,minutes,config(),pd.Timestamp('2026-11-23 10:22:30'),minutes.index[0])
    with pytest.raises(ValueError,match='no joint'):
        joint_signal_time(event,prefixes,minutes,thresholds,settings)


def test_tied_timestamps_are_one_batch_with_numeric_id_order():
    source,minutes,event,thresholds,settings=example()
    source.loc[3,'created_at']=source.loc[2,'created_at']
    minutes=calculate_minute_features(source,MinuteSettings(trade_order='time_then_id'))
    prefixes=trade_prefixes(source,minutes,config(),pd.Timestamp('2026-11-23 10:23'),minutes.index[0])
    assert joint_signal_time(event,prefixes,minutes,thresholds,settings)==pd.Timestamp('2026-11-23 10:22:05')


def test_prefix_mathematics_match_independent_full_recalculation():
    source=trades(['2026-11-20 10:20:01','2026-11-20 10:21:01','2026-11-23 10:20:01',
                   '2026-11-23 10:21:10','2026-11-23 10:21:20','2026-11-23 10:22:55'],
                  [100,101,102,104,103,105],[1,2,3,4,5,6])
    settings=MinuteSettings(trade_order='time_then_id')
    minutes=calculate_minute_features(source,settings)
    prefixes=trade_prefixes(source,minutes,config(),source.created_at.max(),source.created_at.min().floor('min'))
    for timestamp,row in prefixes.iterrows():
        actual=calculate_minute_features(source.loc[source.created_at.le(timestamp)],settings)
        last=actual.iloc[-1]
        assert row['partial_qty']==last.qty_sum
        assert row['partial_diff']==last['diff']
        assert row['partial_value']/row['partial_qty']==pytest.approx(last.vwap_1m)
        expected_z=0 if pd.isna(row['z_std']) or row['z_std']==0 else (row['partial_change']-row['z_mean'])/row['z_std']
        if pd.isna(expected_z):expected_z=0
        assert expected_z==pytest.approx(last.z_score,abs=1e-10)


def test_missing_evidence_fails_instead_of_inventing_a_timestamp():
    source,minutes,event,thresholds,settings=example()
    prefixes=trade_prefixes(source,minutes,config(),source.created_at.max(),minutes.index[0])
    with pytest.raises(ValueError,match='missing event thresholds'):
        joint_signal_time(event,prefixes,minutes,thresholds.iloc[0:0],settings)


def test_no_events_does_not_calculate_clock():
    assert stamp_event_ends([],None,None,None,None)==[]


def test_timestamp_only_callback_persists_seconds_and_keeps_rf_features(live):
    stock=live.original
    source,minutes,event,thresholds,settings=example()
    event.update(security_key=stock.security,target_date=pd.Timestamp('2026-11-05'),
        event_start=pd.Timestamp('2026-11-05 10:59'),event_end=pd.Timestamp('2026-11-05 11:00'),
        event_volume_time=pd.Timestamp('2026-11-05 11:00'),event_confirm_time=pd.Timestamp('2026-11-05 10:59'))
    exact=pd.Timestamp('2026-11-05 11:00:55')
    now=datetime(2026,11,5,11,1)
    live.source.memory[TRACKING_SLOT]=select_live_events(None,[],stock,
        datetime(2026,11,5,10,59),datetime(2026,11,5,10,59),'clock-session').state
    def clock(events):
        return [dict(e,event_end=exact,event_end_time_basis='joint_trade_prefix_v1') for e in events]
    dispatch_sql_events(live.source,stock,[live.original,live.star],live.repositories,
        live.ready,live.jobs,minutes,[event],now,'clock-session',lambda *args:pytest.fail(str(args)),event_clock=clock)
    stored=live.connection.database.execute('SELECT event_end,diff1 FROM outliers').fetchone()
    assert stored[0]=='2026-11-05T11:00:55'
    assert stored[1]==-3.
    snapshot=json.loads(live.connection.database.execute('SELECT event_snapshot_json FROM predictions WHERE no_2_minutes=1').fetchone()[0])
    assert snapshot['event_end']=='2026-11-05T11:00:55'


def test_past_movement_zscore_is_rechecked_at_the_volume_crossing():
    source,minutes,event,thresholds,settings=example()
    index=pd.to_datetime(['2026-11-23 10:21:42','2026-11-23 10:22:05','2026-11-23 10:22:55'])
    prefixes=pd.DataFrame(dict(minute=index.floor('min'),partial_qty=[1,11,12],
        partial_diff=[0,0,0],partial_slope=[0.,0.,0.],partial_change=[10.,0.,0.],
        z_mean=[0.,0.,0.],z_std=[100.,100.,1.],day_minute_count=[2,3,3]),index=index)
    settings=OutlierSettings(min_rows_per_date=1,z_low=-2,z_high=2)
    thresholds['diff_q_high_2h']=100
    assert joint_signal_time(event,prefixes,minutes,thresholds,settings)==index[-1]


def test_stamping_changes_only_timestamp_metadata(monkeypatch):
    import production.realtime.event_clock as module
    source,minutes,event,thresholds,settings=example()
    cfg=config()
    cfg.calculations['outliers']=asdict(settings)
    monkeypatch.setattr(module,'add_rolling_thresholds',lambda *args:thresholds.rename_axis('time').reset_index())
    before=dict(event)
    result=stamp_event_ends([event],source,minutes,cfg,pd.Timestamp('2026-11-23 10:23'))[0]
    assert event==before
    assert result['event_end']==pd.Timestamp('2026-11-23 10:22:55')
    assert result['event_confirm_time']==pd.Timestamp('2026-11-23 10:21:42')
    assert result['event_confirm_minute']==result['p_t_requested_time']==before['event_confirm_time']
    for key,value in before.items():
        if key not in {'event_end','event_confirm_time'}:assert result[key]==value
    assert result['event_end_minute']==before['event_end']
    assert result['event_end_time_basis']=='joint_trade_prefix_v1'


def test_minimum_date_coverage_is_not_backdated():
    source,minutes,event,thresholds,settings=example()
    prefixes=trade_prefixes(source,minutes,config(),source.created_at.max(),minutes.index[0])
    settings=OutlierSettings(min_rows_per_date=4,z_low=-1000,z_high=1000)
    with pytest.raises(ValueError,match='no joint'):
        joint_signal_time(event,prefixes,minutes,thresholds,settings)


def test_nullable_reader_numerics_keep_day_open_direction_zero():
    source,minutes,event,thresholds,settings=example()
    source['price']=source['price'].astype('Float64')
    source['qty']=source['qty'].astype('Int64')
    prefixes=trade_prefixes(source,minutes,config(),source.created_at.max(),minutes.index[0])
    assert prefixes.iloc[0]['partial_diff']==0
    assert joint_signal_time(event,prefixes,minutes,thresholds,settings)==pd.Timestamp('2026-11-23 10:22:55')


def test_exact_created_at_is_separate_from_rounded_market_minute():
    source,minutes,event,thresholds,settings=example()
    source['source_event_at']=pd.to_datetime(['2026-11-23 10:19:52.100',
        '2026-11-23 10:20:42.300','2026-11-23 10:21:05.400','2026-11-23 10:21:55.600'])
    prefixes=trade_prefixes(source,minutes,config(),pd.Timestamp('2026-11-23 10:23'),minutes.index[0])
    exact=joint_signal_time(event,prefixes,minutes,thresholds,settings)
    assert exact==pd.Timestamp('2026-11-23 10:21:55.600')
    assert event['event_end']==pd.Timestamp('2026-11-23 10:22')
    np.testing.assert_array_equal(source['created_at'].dt.second,[1,42,5,55])


def test_invalid_exact_clock_is_not_silently_replaced():
    source,minutes,event,thresholds,settings=example()
    source['source_event_at']=pd.NaT
    with pytest.raises(ValueError,match='exact source times'):
        trade_prefixes(source,minutes,config(),source.created_at.max(),minutes.index[0])


def test_exact_end_before_bar_label_keeps_original_y_area():
    from production.services.labels import attach_targets
    minutes=pd.DataFrame(dict(Y=[2,-2],price_1m=[100.,99.]),
        index=pd.to_datetime(['2026-11-23 10:21','2026-11-23 10:22']))
    old=dict(event_id=1,event_status='CONFIRMED',event_start=pd.Timestamp('2026-11-23 10:21'),
        event_end=pd.Timestamp('2026-11-23 10:22'),event_volume_time=pd.Timestamp('2026-11-23 10:22'),
        event_confirm_time=pd.Timestamp('2026-11-23 10:21'))
    exact=dict(old,event_end=pd.Timestamp('2026-11-23 10:21:55.600'))
    settings=SimpleNamespace(forward_minutes=2,target_tolerance_minutes=1,target='Y_hat')
    assert attach_targets(pd.DataFrame([old]),minutes,settings)==attach_targets(pd.DataFrame([exact]),minutes,settings)

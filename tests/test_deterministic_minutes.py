"""Deterministic numeric trade ordering, closed-bar stability and live publication."""
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from test_minute_features import trades
from test_sql_prediction_jobs import live,runtime_config
from production.minute_features import calculate_minute_features,MinuteSettings
from production.realtime.live_events import TRACKING_SLOT,select_live_events
from trading.job_cycle import dispatch_sql_events


def settings():
    return MinuteSettings(trade_order='time_then_id')


def test_numeric_id_order_controls_direction_and_closing_price():
    frame=trades(['2026-11-18 10:20:00']*3,[99.,100.,101.],[1,1,1])
    frame['source_id_key']=['1003','1001','1002']
    row=calculate_minute_features(frame,settings()).iloc[0]
    assert row['count_U']==row['count_D']==1
    assert row['diff']==0 and row['price_1m']==99


def test_ids_are_numeric_not_lexicographic_and_do_not_lose_precision():
    frame=trades(['2026-11-18 10:20:00']*4,[100.,101.,102.,103.],[1]*4)
    frame['source_id_key']=['10','2','18446744073709551617','18446744073709551616']
    row=calculate_minute_features(frame,settings()).iloc[0]
    assert row['price_1m']==102.
    assert row['count_U']==1 and row['count_D']==2


def test_reordering_tied_input_rows_leaves_features_unchanged():
    frame=trades(['2026-11-18 10:20:00']*3+['2026-11-18 10:21:00']*3,
                 [100,101,99,98,103,102],[1]*6)
    expected=calculate_minute_features(frame,settings())
    shuffled=frame.iloc[[2,0,1,5,3,4]].reset_index(drop=True)
    actual=calculate_minute_features(shuffled,settings())
    assert_frame_equal(expected,actual,check_exact=True)


def test_future_trades_do_not_change_closed_diff_or_prices():
    frame=trades(['2026-11-18 10:20:00']*3+['2026-11-18 10:21:00']*3,
                 [100,101,99,98,103,102],[1]*6)
    before=calculate_minute_features(frame,settings())
    later=trades(['2026-11-18 10:22:00','2026-11-18 10:23:00'],[104,110],[2,3])
    later['source_id_key']=['100','101']
    after=calculate_minute_features(pd.concat([frame,later],ignore_index=True),settings()).loc[before.index]
    # Global-dataset Z-score deliberately remains future-dependent.
    assert_frame_equal(before.drop(columns='z_score'),after.drop(columns='z_score'),check_exact=True)


def test_missing_minutes_use_previous_observed_trade_and_day_resets():
    frame=trades(['2026-11-18 10:20:00','2026-11-18 10:25:00','2026-11-19 10:20:00'],[100,101,90],[1]*3)
    result=calculate_minute_features(frame,settings())
    assert result['diff'].tolist()==[0,1,0]
    assert result['price_diff_1m'].iloc[1]==1
    assert pd.isna(result['price_diff_1m'].iloc[2])


def test_nonnumeric_ids_rejected_only_in_numeric_order_mode():
    frame=trades()
    frame.loc[0,'source_id_key']='abc'
    with pytest.raises(ValueError,match='numeric source IDs'):
        calculate_minute_features(frame,settings())
    calculate_minute_features(frame)


def test_zscore_formula_is_unchanged():
    frame=trades()
    result=calculate_minute_features(frame,settings())
    changes=result['price_diff_1m']
    expected=((changes-changes.mean())/changes.std()).fillna(0)
    np.testing.assert_array_equal(result['z_score'],expected)


def test_confirmation_publishes_without_waiting_for_search_horizon(live):
    # Movement at 10:59 is already known when Volume at 11:00 is found.
    stock=live.original
    candidate=dict(security_key=stock.security,target_date=pd.Timestamp('2026-11-05'),
                   event_id=1000660,event_start=pd.Timestamp('2026-11-05 10:59'),
                   event_end=pd.Timestamp('2026-11-05 11:00'),
                   event_volume_time=pd.Timestamp('2026-11-05 11:00'),
                   event_confirm_time=pd.Timestamp('2026-11-05 10:59'),event_status='CONFIRMED',diff1=-3.)
    now=datetime(2026,11,5,11,0,10)
    live.source.memory[TRACKING_SLOT]=select_live_events(None,[],stock,
        datetime(2026,11,5,10,59),datetime(2026,11,5,10,59),'sql-session').state
    result=dispatch_sql_events(live.source,stock,[live.original,live.star],live.repositories,
        live.ready,live.jobs,pd.DataFrame(),[candidate],now,'sql-session',lambda *args:pytest.fail(str(args)))
    assert result['newly_confirmed_events']==1
    assert live.connection.database.execute('SELECT prediction_time,no_2_minutes FROM predictions').fetchall()==[('2026-11-05T11:00:10',1)]
    assert candidate['event_end']==max(candidate['event_volume_time'],candidate['event_confirm_time'])

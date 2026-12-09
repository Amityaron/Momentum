"""Reconstruct second-level joint signal times from the available trade prefix.

Minute features and confirmation selection remain unchanged. This is market-time
reconstruction, not proof of when records arrived at the SQL server.
"""

import numpy as np
import pandas as pd

from production.minute_features import filter_trading_hours
from production.outliers import prepare_event_minutes, add_rolling_thresholds
from production.realtime.processor import runtime_minute_settings, outlier_settings


def trade_prefixes(deals, minutes, config, asof, lower):
    settings = runtime_minute_settings(config)
    trades = deals.loc[deals['created_at'].le(asof) & deals['jumbo'].eq(0)].copy()
    trades['price'] = trades['price'].astype('float64')
    trades['qty'] = trades['qty'].astype('int64')
    trades = trades.sort_values(['created_at', 'source_id_key'], kind='stable',
        key=lambda column: column.map(int) if column.name == 'source_id_key' else column)
    trades = filter_trading_hours(trades, settings)
    changes = trades.groupby('target_date')['price'].diff()
    trades['direction'] = changes.gt(0).astype(int) - changes.lt(0).astype(int)
    trades['minute'] = trades['created_at'].dt.floor('min')
    trades = trades.loc[trades['created_at'].ge(lower)].copy()
    trades['clock_time'] = pd.to_datetime(trades.get('source_event_at', trades['created_at']), errors='coerce')
    if trades['clock_time'].isna().any() or not trades['clock_time'].is_monotonic_increasing:
        raise ValueError('EVENT_CLOCK_UNAVAILABLE: exact source times must be valid and ordered consistently with trade IDs')
    if trades['clock_time'].gt(asof).any():
        raise ValueError('EVENT_CLOCK_UNAVAILABLE: exact source time is later than the snapshot')
    groups = trades.groupby('minute', sort=False)
    trades['partial_qty'] = groups['qty'].cumsum()
    trades['value'] = trades['price'].astype(float) * trades['qty'].astype(float)
    trades['partial_value'] = trades.groupby('minute', sort=False)['value'].cumsum()
    trades['partial_diff'] = trades.groupby('minute', sort=False)['direction'].cumsum()
    # Equal market timestamps are one observable batch, regardless of ID order.
    trades = trades.drop_duplicates('clock_time', keep='last')
    trades = trades.loc[trades['partial_qty'].gt(0)].copy()
    dates = minutes.index.normalize()
    previous_price = minutes.groupby(dates)['price_1m'].shift()
    previous_vwap = minutes.groupby(dates)['vwap_1m'].shift()
    day_counts = pd.Series(minutes.groupby(dates).cumcount().to_numpy() + 1, index=minutes.index)
    trades['day_minute_count'] = trades['minute'].map(day_counts)
    trades['partial_change'] = trades['price'].astype(float) - trades['minute'].map(previous_price)
    trades['partial_slope'] = trades['partial_value'] / trades['partial_qty'] - trades['minute'].map(previous_vwap)
    # Preserve the approved full-prefix global mean and sample standard deviation.
    differences = minutes['price_diff_1m']
    count = differences.notna().cumsum().shift(fill_value=0)
    total = differences.fillna(0).cumsum().shift(fill_value=0)
    center = float(differences.dropna().iloc[0]) if differences.notna().any() else 0.0
    centered = differences - center
    sums = centered.fillna(0).cumsum().shift(fill_value=0)
    squares = centered.pow(2).fillna(0).cumsum().shift(fill_value=0)
    valid = trades['partial_change'].notna().astype(int)
    trades['z_count'] = trades['minute'].map(count) + valid
    trades['z_mean'] = (trades['minute'].map(total) + trades['partial_change'].fillna(0)) / trades['z_count']
    current = (trades['partial_change'] - center).fillna(0)
    sum_centered = trades['minute'].map(sums) + current
    sum_squares = trades['minute'].map(squares) + current.pow(2)
    variance = (sum_squares - sum_centered.pow(2) / trades['z_count']) / (trades['z_count'] - 1)
    trades['z_std'] = np.sqrt(variance.clip(lower=0))
    return trades.set_index('clock_time', drop=False)


def signal_times(event, prefixes, minutes, thresholds, settings):
    volume = pd.Timestamp(event['event_volume_time'])
    movement = pd.Timestamp(event['event_confirm_time'])
    if volume not in thresholds.index or movement not in thresholds.index:
        raise ValueError('EVENT_CLOCK_UNAVAILABLE: missing event thresholds')
    timeline = prefixes.loc[prefixes['minute'].ge(min(volume, movement))].copy()
    if timeline.empty:
        raise ValueError('EVENT_CLOCK_UNAVAILABLE: no timestamped trades for confirmed event')
    def trajectory(minute, column):
        own = prefixes.loc[prefixes['minute'].eq(minute), column]
        return own.reindex(timeline.index, method='ffill')
    qty = trajectory(volume, 'partial_qty')
    diff = trajectory(movement, 'partial_diff')
    slope = trajectory(movement, 'partial_slope')
    change = trajectory(movement, 'partial_change')
    z = ((change - timeline['z_mean']) / timeline['z_std']).replace([np.inf,-np.inf], np.nan).fillna(0)
    v = thresholds.loc[volume]
    m = thresholds.loc[movement]
    volume_on = qty.ge(v['qty_sum_q95_2h'])
    movement_on = (diff.le(m['diff_q_low_2h']) | diff.ge(m['diff_q_high_2h']) |
                   slope.le(m['vwap_slope_q_low_2h']) | slope.ge(m['vwap_slope_q_high_2h']) |
                   z.le(settings.z_low) | z.ge(settings.z_high))
    # Missing values before either minute's first eligible trade are not signals.
    both = volume_on & movement_on & diff.notna() & timeline['day_minute_count'].ge(settings.min_rows_per_date)
    matches = timeline.index[both]
    if matches.empty:
        raise ValueError('EVENT_CLOCK_UNAVAILABLE: confirmed minute flags have no joint trade-prefix crossing')
    joint = matches[0]
    confirmed = (movement_on & diff.notna()).loc[:joint]
    inactive = np.flatnonzero(~confirmed.to_numpy(dtype=bool))
    crossing = inactive[-1] + 1 if len(inactive) else 0
    return joint, confirmed.index[crossing]


def joint_signal_time(event, prefixes, minutes, thresholds, settings):
    return signal_times(event, prefixes, minutes, thresholds, settings)[0]


def stamp_event_ends(events, deals, minutes, config, asof):
    """Stamp selected new events only, without changing any RF input values."""
    if not events:
        return events
    settings = outlier_settings(config)
    prepared, _ = prepare_event_minutes(minutes, settings)
    thresholds = add_rolling_thresholds(prepared, settings).set_index('time')
    lower = min(min(pd.Timestamp(e['event_volume_time']), pd.Timestamp(e['event_confirm_time'])) for e in events)
    prefixes = trade_prefixes(deals, minutes, config, pd.Timestamp(asof), lower)
    result = []
    for event in events:
        if event.get('event_end_time_basis') == 'joint_trade_prefix_v1':
            result.append(event)
            continue
        exact, confirmation = signal_times(event, prefixes, minutes, thresholds, settings)
        minute = pd.Timestamp(event['event_confirm_time'])
        result.append(dict(event, event_end=exact, event_confirm_time=confirmation,
            event_confirm_minute=minute, p_t_requested_time=minute,
            event_end_minute=pd.Timestamp(event['event_end']),
            event_end_time_basis='joint_trade_prefix_v1',
            event_end_time_source='recorder_trades_log.created_at' if 'source_event_at' in deals else 'normalized_trade_time',
            event_end_reconstructed_asof=pd.Timestamp(asof)))
    return result

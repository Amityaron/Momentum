"""Prior-only Stage quantiles over a compressed trading-session clock."""
import numpy as np
import pandas as pd

from production.stage_clock import trading_axis, wall_times


def classify_rolling_stage(features, settings, debug_sink=None):
    from production.book_stage import DISTANCES, THRESHOLDS, _initialize_stages
    data, axis, sessions = trading_axis(features.sort_values('created_at',kind='stable'),settings.calendar)
    data = _initialize_stages(data)
    if data.empty:
        data.attrs['book_stage'] = dict(history_mode='rolling_trading', rolling_minutes=settings.rolling_minutes,
                                        stage_ready_rows=0, stage_counts={})
        return data
    for column in DISTANCES:
        data[column] = pd.to_numeric(data[column],errors="raise").replace([np.inf,-np.inf],np.nan)
    width = pd.Timedelta(minutes=settings.rolling_minutes).value
    left = np.searchsorted(axis,axis-width,side='left')
    right = np.searchsorted(axis,axis,side='left')
    complete = axis-width >= axis[0]
    index = pd.to_timedelta(axis,unit='ns')
    first = ~index.duplicated(keep='first')
    quantiles = (settings.distance_quantile,)*2+(settings.distance_hat_quantile,)*2
    for output,column,quantile in zip(THRESHOLDS,DISTANCES,quantiles):
        values = pd.to_numeric(data[column],errors='raise').replace([np.inf,-np.inf],np.nan)
        values.index = index
        rolled = values.rolling(pd.Timedelta(width,unit='ns'),closed='left',min_periods=1).quantile(quantile)
        # Tied rows must not train on earlier rows at the same timestamp.
        data[output] = rolled.iloc[np.flatnonzero(first)].reindex(index).to_numpy()
    ready = complete & np.isfinite(data[list(THRESHOLDS)].to_numpy()).all(axis=1)
    data['stage_ready'] = ready
    data['rolling_train_rows'] = right-left
    data['rolling_train_end'] = data['created_at']
    data['rolling_train_start'] = wall_times(axis-width,sessions)
    data.loc[~complete,'rolling_train_start'] = pd.NaT
    data['prediction_start'] = data['created_at']
    data['prediction_end'] = data['created_at']+pd.Timedelta(1,unit='ns')
    data['prediction_window_id'] = pd.Series(pd.factorize(axis)[0]+1,dtype='Int64')
    values = data.loc[ready]
    if not values.empty:
        low_bid = values['distance_bid'].lt(values[THRESHOLDS[0]])
        low_ask = values['distance_ask'].lt(values[THRESHOLDS[1]])
        mode_b = low_bid & values['distance_ask_hat'].gt(values[THRESHOLDS[3]])
        mode_a = low_ask & values['distance_bid_hat'].gt(values[THRESHOLDS[2]])
        data.loc[ready,'stage'] = np.select([low_bid & low_ask,mode_b,mode_a],['W','B','A'],default='N')
    if debug_sink:
        debug_sink('rolling_thresholds',data[['created_at','rolling_train_start','rolling_train_end','rolling_train_rows','stage_ready',*THRESHOLDS]].copy())
        debug_sink('stage_classifications',data)
    data.attrs['book_stage'] = dict(history_mode='rolling_trading',rolling_minutes=settings.rolling_minutes,
        stage_ready_rows=int(ready.sum()),stage_counts=data['stage'].value_counts().to_dict(),
        window_closed='left',same_timestamp_excluded=True,
        legacy_block_diagnostics='Not populated in rolling mode',
        future_dependencies=['delta_ms_day uses the next eligible Book and is diagnostic only'])
    return data

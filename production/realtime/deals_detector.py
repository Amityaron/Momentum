"""Detect live candidates from Deals while Stage enrichment runs independently."""
import pandas as pd

from production.minute_features import calculate_minute_features
from production.outliers import add_rolling_thresholds, add_signal_flags, prepare_event_minutes
from production.realtime.processor import outlier_settings, runtime_minute_settings


def detect(deals, config, asof):
    settings = outlier_settings(config)
    available = deals.loc[deals['created_at'].le(asof)]
    minutes = calculate_minute_features(available, runtime_minute_settings(config))
    prepared, _ = prepare_event_minutes(minutes, settings)
    today = prepared.loc[prepared['target_date'].eq(pd.Timestamp(asof).normalize())]
    day = add_signal_flags(add_rolling_thresholds(today, settings), settings)
    movements = day.loc[day['move_outlier'], 'time']
    candidates = []
    for anchor in day.loc[day['vol_outlier'], 'time']:
        lower = anchor - pd.Timedelta(minutes=settings.lookback_minutes)
        upper = anchor + pd.Timedelta(minutes=settings.lookforward_minutes)
        matches = movements.loc[movements.between(lower, upper) & movements.ne(anchor)]
        match = min(matches, key=lambda t: (abs(t - anchor), t), default=pd.NaT)
        candidates.append(dict(event_id=1_000_000 + anchor.hour * 60 + anchor.minute,
                               event_volume_time=anchor, event_confirm_time=match,
                               event_status='CONFIRMED' if pd.notna(match) else 'PRELIMINARY'))
    return minutes, candidates

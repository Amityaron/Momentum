"""Map available market sessions to a continuous trading-time axis."""
from dataclasses import dataclass
from datetime import time

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TradingClockSettings:
    rule_change_date: str = '2026-01-01'
    before_weekdays: tuple[int, ...] = (6, 0, 1, 2, 3)
    after_weekdays: tuple[int, ...] = (0, 1, 2, 3)
    before_start: str = '10:20'
    before_end: str = '17:00'
    after_start: str = '10:20'
    after_end: str = '17:20'
    friday_start: str = '10:20'
    friday_end: str = '13:25'
    excluded_dates: tuple[str, ...] = ()

    def __post_init__(self):
        pd.Timestamp(self.rule_change_date)
        for prefix in ('before', 'after', 'friday'):
            if time.fromisoformat(getattr(self, prefix+'_start')) >= time.fromisoformat(getattr(self, prefix+'_end')):
                raise ValueError('Stage session start must precede its end')

    def bounds(self, day):
        day = pd.Timestamp(day)
        if str(day.date()) in self.excluded_dates:
            return None
        if day < pd.Timestamp(self.rule_change_date):
            prefix = 'before' if day.weekday() in self.before_weekdays else None
        elif day.weekday() == 4:
            prefix = 'friday'
        else:
            prefix = 'after' if day.weekday() in self.after_weekdays else None
        if prefix is None:
            return None
        return tuple(pd.Timestamp.combine(day.date(), time.fromisoformat(getattr(self, prefix+suffix)))
                     for suffix in ('_start', '_end'))


def trading_axis(features, clock):
    """Sessions are [open, close). Missing observed dates add no phantom session."""
    pieces, coordinates, sessions = [], [], []
    offset = 0
    for day, group in features.groupby('trading_date', sort=True):
        bounds = clock.bounds(day)
        if bounds is None:
            continue
        start, end = bounds
        group = group.loc[group['created_at'].ge(start) & group['created_at'].lt(end)]
        if group.empty:
            continue
        pieces.append(group)
        coordinates.extend((group['created_at']-start).astype('timedelta64[ns]').astype('int64')+offset)
        sessions.append((offset, start, end))
        offset += (end-start).value
    if not pieces:
        return features.iloc[:0].copy(), np.array([], dtype='int64'), sessions
    return pd.concat(pieces).reset_index(drop=True), np.asarray(coordinates,dtype='int64'), sessions


def wall_times(coordinates, sessions):
    starts = np.asarray([row[0] for row in sessions], dtype='int64')
    rows = np.maximum(0,np.searchsorted(starts, coordinates, side='right')-1)
    origins = np.asarray([row[1].value for row in sessions],dtype='int64')
    return pd.to_datetime(origins[rows]+coordinates-starts[rows])

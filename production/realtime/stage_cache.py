"""Reuse minute matches when their Deals and matching Books remain unchanged."""
import pandas as pd

from production.stage_matcher import (
    _match_minute, calculate_stage_features, prepare_stage_books, volume_keys,
)

BOOK_FIELDS = ('created_at', 'total_volume', 'stage', 'source_id_key',
               'security_key', 'stage_ready')


def frame_signature(frame):
    return (tuple(frame.columns), tuple(map(str, frame.dtypes)),
            pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())


def match_changed_day(trades, books, previous):
    prepared = prepare_stage_books(books).sort_values('created_at').reset_index(drop=True)
    lookup = prepared.groupby('_volume_key', sort=False).indices
    fingerprints = pd.util.hash_pandas_object(prepared[list(BOOK_FIELDS)], index=False).to_numpy()
    row_order = prepared['_stage_row_id'].to_numpy()
    trades = trades.assign(_volume_key=volume_keys(trades['turnover']))
    security = str(trades['security_key'].iloc[0])
    dependencies = {}
    updated = {}
    features, audits = [], []
    for minute, group in trades.groupby(trades['created_at'].dt.floor('min'), sort=True):
        keys = tuple(group['_volume_key'])
        for key in set(keys).difference(dependencies):
            indices = lookup.get(key)
            dependencies[key] = (b'' if indices is None else
                fingerprints[indices[row_order[indices].argsort()]].tobytes())
        signature = (security, keys, tuple(dependencies[key] for key in keys))
        cached = previous.get(minute)
        if cached is not None and cached[0] == signature:
            values, audit = cached[1:]
        else:
            values, audit = _match_minute(group, prepared, lookup, security)
        updated[minute] = (signature, values, audit)
        features.append(dict(created_at=minute, security_key=security, **values))
        audits.append(audit)
    return pd.DataFrame(features).set_index('created_at'), pd.DataFrame(audits), updated


class StageMatchCache:
    def __init__(self):
        self.reset()

    def reset(self):
        self.days = {}
        self.stats = {}

    def calculate(self, eligible, classified):
        if eligible.empty:
            return calculate_stage_features(eligible, classified)
        features, audits, updated = [], [], {}
        reused = recomputed = 0
        dates = classified['created_at'].dt.normalize()
        for day, trades in eligible.groupby(eligible['created_at'].dt.normalize(), sort=True):
            books = classified.loc[dates.eq(day)]
            signature = (frame_signature(trades), frame_signature(books[list(BOOK_FIELDS)]))
            previous = self.days.get(day)
            if previous is not None and previous[0] == signature:
                result, audit, minute_cache = previous[1:]
                reused += 1
            else:
                result, audit, minute_cache = match_changed_day(trades, books, previous[3] if previous else {})
                recomputed += 1
            updated[day] = (signature, result, audit, minute_cache)
            features.append(result)
            audits.append(audit)
        # Drop days that leave the bounded source history.
        self.days = updated
        self.stats = dict(reused_days=reused, recomputed_days=recomputed)
        return pd.concat(features), pd.concat(audits, ignore_index=True)

"""Current-day source availability from the already fetched snapshot."""
import pandas as pd


def current_day_sources(pair, asof):
    asof = pd.Timestamp(asof)
    counts, latest = {}, {}
    for kind in ('books', 'deals'):
        frame = pair[kind]
        if frame.empty:
            counts[kind], latest[kind] = 0, None
            continue
        times = frame['created_at'].loc[frame['created_at'].le(asof)]
        counts[kind] = int(times.ge(asof.normalize()).sum())
        latest[kind] = times.max().isoformat() if not times.empty else None
    return dict(target_date=str(asof.date()), today_source_rows=counts,
                last_source_time=latest, missing_sources=[kind for kind,count in counts.items() if count == 0])

"""Preserved offline minute labels and forward event targets, without model fitting."""
from datetime import timedelta

import pandas as pd

from production.event_features import aggregate_y
from production.generate_y import generate_offline_y
from production.minute_features import calculate_minute_features
from production.realtime.processor import runtime_minute_settings
from production.trend_windows import LabelSettings


def label_deals(deals, config):
    minutes = calculate_minute_features(deals, runtime_minute_settings(config))
    return generate_offline_y(minutes, LabelSettings(**config.calculations["offline_y"]))[0]


def attach_targets(events, minutes, settings):
    """Keep event_start+2, same-day forward search and the original -1/1 mapping."""
    usable = minutes.loc[minutes["Y"].notna() & minutes["price_1m"].notna()].sort_index()
    mapping = {-2: -2, -1: 0, 0: 0, 1: 0, 2: 2, 99: 99}
    results = []
    for event in events.to_dict("records"):
        start = pd.Timestamp(event["event_start"])
        end = pd.Timestamp(event["event_end"])
        confirmation = event.get("p_t_requested_time")
        if confirmation is None or pd.isna(confirmation):
            confirmation = event.get("event_confirm_time")
        anchors = [event.get("event_volume_time"), confirmation]
        if all(value is not None and pd.notna(value) for value in anchors):
            # Labels retain the original minute area when the live clock is exact.
            end = max(pd.Timestamp(value) for value in anchors)
        requested = start + pd.Timedelta(minutes=settings.forward_minutes)
        valid = usable.loc[(usable.index >= requested) & (usable.index <= requested + pd.Timedelta(minutes=settings.target_tolerance_minutes)) & (usable.index.normalize() == start.normalize())]
        target = int(mapping[int(valid.iloc[0]["Y"])]) if len(valid) else None
        original = event.get("Y_agg")
        # Historical aggregates can contain overlap ownership not reconstructible
        # from start/end alone. Keep their existing nonmissing values unchanged.
        if event.get("event_status", "HISTORICAL") == "HISTORICAL" and original is not None and pd.notna(original):
            aggregate = int(original)
        else:
            area = minutes.loc[(minutes.index >= start) & (minutes.index <= end), "Y"]
            value = aggregate_y(area)
            aggregate = int(value) if pd.notna(value) else None
        if settings.target == "Y_hat":
            target = mapping.get(aggregate)
            requested = pd.NaT
            valid = usable.iloc[0:0]
        results.append({"target_date": start.date(), "event_id": int(event["event_id"]), "Y": aggregate, "Y_hat": mapping.get(aggregate), "target": target, "requested": requested.to_pydatetime() if pd.notna(requested) else None, "actual": valid.index[0].to_pydatetime() if len(valid) else None, "status": "COMPLETE" if target is not None else "MISSING_TARGET"})
    return results


def complete_day_labels(repository, config, day, deals, now):
    events = repository.events(day, day + timedelta(days=1))
    if events.empty:
        return {"events": 0, "labelled": 0, "missing_targets": 0}
    if deals.empty:
        raise ValueError("Cannot label existing events without Deals for their date")
    minutes = label_deals(deals, config)
    labels = attach_targets(events, minutes, config.rf)
    with repository.transaction():
        repository.update_labels(labels, now)
    return {"events": len(labels), "labelled": sum(row["target"] is not None for row in labels), "missing_targets": sum(row["target"] is None for row in labels)}

"""Intraminute event snapshots from received data only, with stable volume anchors.

This is a new available-prefix policy, not a claim of parity with full-year
historical features or an old trained model. Original formulas remain frozen.
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from production.book_stage import calculate_book_stage
from production.event_features import aggregate_event_areas
from production.minute_features import calculate_minute_features, filter_trading_hours
from production.outliers import OutlierSettings, add_rolling_thresholds, add_signal_flags, prepare_event_minutes
from production.stage_matcher import calculate_stage_features, join_stage_features, prepare_stage_books, volume_keys
from production.calculation_settings import book_settings
from production.calculation_settings import minute_settings
from production.realtime.price_features import add_price_features


def runtime_minute_settings(config):
    settings = minute_settings(config.calculations)
    return replace(settings, after_start=config.schedule["open"], friday_start=config.schedule["open"], after_end=config.schedule["close"], friday_end=config.schedule["friday_close"])


def partial_stage_durations(eligible, classified, minute, cutoff):
    totals = {f"Stage_time_{letter}": 0.0 for letter in "ABW"}
    books = prepare_stage_books(classified)
    trades = eligible.loc[eligible["created_at"].dt.floor("min").eq(minute)]
    keys = set(volume_keys(trades["turnover"]))
    selected = books.loc[books["target_date"].eq(minute.normalize()) & books["_volume_key"].isin(keys)].sort_values("created_at", kind="stable")
    records = list(selected[["created_at", "stage"]].itertuples(index=False, name=None))
    for index, (start, stage) in enumerate(records):
        if stage not in "ABW":
            continue
        end = min(records[index + 1][0] if index + 1 < len(records) else cutoff, cutoff)
        duration = (end - max(start, minute)).total_seconds()
        totals[f"Stage_time_{stage}"] += max(0.0, duration)
    return {name: round(value, 6) for name, value in totals.items()}


def snapshot_minutes(books, deals, config, asof):
    asof = pd.Timestamp(asof)
    if asof.tzinfo is not None:
        raise ValueError("Runtime snapshots use naive local market timestamps")
    books = books.loc[books["created_at"].le(asof)].copy()
    deals = deals.loc[deals["created_at"].le(asof)].copy()
    if books.empty or deals.empty:
        raise ValueError("A snapshot needs nonempty available Books and Deals")
    settings = runtime_minute_settings(config)
    minutes = calculate_minute_features(deals, settings)
    classified = calculate_book_stage(books, book_settings(config.calculations, config.schedule))
    if classified.empty:
        raise ValueError("No eligible Books for this snapshot")
    today_books = classified.loc[classified["created_at"].dt.normalize().eq(asof.normalize())]
    if today_books.empty or not today_books["stage_ready"].all():
        raise ValueError("Insufficient eligible Book history for current-day Stage, unavailable history is not Stage N")
    eligible = filter_trading_hours(deals.loc[deals["jumbo"].eq(0)], settings)
    stages, _ = calculate_stage_features(eligible, classified)
    minutes = join_stage_features(minutes, stages)
    current = asof.floor("min")
    if current in minutes.index:
        values = partial_stage_durations(eligible, classified, current, asof)
        for name, value in values.items():
            minutes.loc[current, name] = value
    return minutes


def outlier_settings(config):
    values = dict(config.calculations["outliers"])
    values["movement_quantiles"] = tuple(values["movement_quantiles"])
    return OutlierSettings(**values)


def provisional_events(minutes, config, asof):
    """Volume alone opens a preliminary event, movement may confirm it later."""
    settings = outlier_settings(config)
    prepared, _ = prepare_event_minutes(minutes, settings)
    flagged = add_rolling_thresholds(prepared, settings)
    parts = [add_signal_flags(day, settings) for _, day in flagged.groupby("target_date")]
    if not parts:
        return []
    flagged = pd.concat(parts)
    day = flagged.loc[flagged["target_date"].eq(pd.Timestamp(asof).normalize())].sort_values("time")
    events = []
    for _, volume in day.loc[day["vol_outlier"]].iterrows():
        anchor = volume["time"]
        lower = anchor - pd.Timedelta(minutes=settings.lookback_minutes)
        upper = anchor + pd.Timedelta(minutes=settings.lookforward_minutes)
        movements = day.loc[day["move_outlier"] & day["time"].between(lower, upper) & day["time"].ne(anchor)].copy()
        if movements.empty:
            confirmed, confirmation = False, anchor
        else:
            movements["distance"] = (movements["time"] - anchor).abs()
            confirmed = True
            confirmation = movements.sort_values(["distance", "time"], kind="stable").iloc[0]["time"]
        start, end = min(anchor, confirmation), max(anchor, confirmation)
        area = day.loc[day["time"].between(start, end)].copy()
        identity = 1000000 + anchor.hour * 60 + anchor.minute
        area["event_area"] = True
        area["event_id"] = identity
        area["event_start"] = start
        area["event_end"] = end
        area["event_volume_time"] = anchor
        area["event_confirm_time"] = confirmation if confirmed else pd.NaT
        area["event_distance_minutes"] = abs((confirmation - anchor).total_seconds()) / 60
        area["event_relation"] = "pending" if not confirmed else "move_before_volume" if confirmation < anchor else "move_after_volume"
        result = aggregate_event_areas(area).iloc[0].to_dict()
        result["event_status"] = "CONFIRMED" if confirmed else "PRELIMINARY"
        events.append(result)
    return events


def process_snapshot(books, deals, config, asof):
    minutes = snapshot_minutes(books, deals, config, asof)
    events = provisional_events(minutes, config, asof)
    events = add_price_features(events, minutes, config, asof)
    for event in events:
        missing = set(config.rf.features) - set(event)
        if missing:
            raise ValueError(f"Configured live features are not calculated: {sorted(missing)}")
    return minutes, events

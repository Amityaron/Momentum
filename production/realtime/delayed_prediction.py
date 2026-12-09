"""Prediction timing and price refresh for already accepted live events."""
from datetime import timedelta
import pandas as pd
from production.realtime.price_features import add_price_features

DELAYED_POLICY = "delayed_median_imputation_v1"


def prediction_due_at(event, config):
    delay = config.raw.get("prediction_delay_minutes", 2)
    if delay:
        base = pd.Timestamp(event["event_end"])
        if pd.isna(base):
            raise ValueError("A delayed prediction requires a valid event_end")
        return base + pd.Timedelta(minutes=delay)
    base = event.get("p_t_requested_time")
    return pd.Timestamp(event["event_confirm_time"] if base is None or pd.isna(base) else base)


def prediction_session_open(config, now):
    if config.during_market(now):
        return True
    if not config.trading_date(now.date()):
        return False
    close = config.close_time(now.date())
    grace = timedelta(minutes=config.raw.get("prediction_delay_minutes", 2) + 1,
                      seconds=config.raw.get("poll_seconds", 60))
    return close < now <= close + grace


def refresh_prediction_prices(event, minutes, config, asof):
    original = {key: value for key, value in event.items()
                if not key.startswith("p_t_") and not key.startswith("pct_change_p_t")}
    for name in ("target_date", "event_start", "event_end", "event_volume_time", "event_confirm_time"):
        if original.get(name) is not None and pd.notna(original[name]):
            original[name] = pd.Timestamp(original[name])
    anchor = event.get("p_t_requested_time")
    if anchor is None or pd.isna(anchor):
        return add_price_features([original], minutes, config, asof)[0]
    exact = original["event_confirm_time"]
    original["event_confirm_time"] = pd.Timestamp(anchor)
    refreshed = add_price_features([original], minutes, config, asof)[0]
    return dict(refreshed, event_confirm_time=exact, p_t_requested_time=pd.Timestamp(anchor))

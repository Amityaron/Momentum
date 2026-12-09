"""Price enrichment from received rows, ready for publication as inputs arrive."""
import pandas as pd

from production.event_features import enrich_event_prices
from production.outliers import OutlierSettings

PRICE_FEATURES = {
    "pct_change_p_t_vs_p_t_minus_2",
    "pct_change_p_t_plus_2_vs_p_t",
    "pct_change_p_t_plus_2_vs_p_t_minus_2",
}


def add_price_features(events, minutes, config, asof):
    """Reuse historical nearest-price rules without admitting future input rows."""
    if not events or not PRICE_FEATURES.intersection(config.rf.features):
        return events
    result = [dict(event, **{name: None for name in PRICE_FEATURES}) for event in events]
    confirmed = [event for event in result if pd.notna(event.get("event_confirm_time"))]
    if not confirmed:
        return result
    rows = minutes.loc[minutes.index <= pd.Timestamp(asof), ["price_1m"]].copy()
    rows.index.name = "time"
    rows = rows.reset_index()
    rows["target_date"] = rows["time"].dt.normalize()
    values = dict(config.calculations["outliers"])
    values["movement_quantiles"] = tuple(values["movement_quantiles"])
    enriched = enrich_event_prices(pd.DataFrame(confirmed), rows, OutlierSettings(**values))
    by_id = {int(event["event_id"]): event for event in enriched.to_dict("records")}
    return [dict(event, **by_id.get(int(event["event_id"]), {})) for event in result]


def prediction_ready(event, config, asof):
    """Missing price inputs remain pending instead of becoming imputed signals."""
    selected = PRICE_FEATURES.intersection(config.rf.features)
    delay = config.raw.get("prediction_delay_minutes", 0)
    if not selected and not delay:
        return True
    confirmation = event.get("event_confirm_time")
    if pd.isna(confirmation) or confirmation is None:
        return False
    anchor = max(pd.Timestamp(confirmation), pd.Timestamp(event["event_volume_time"]))
    if pd.Timestamp(asof) < anchor + pd.Timedelta(minutes=delay):
        return False
    return all(pd.notna(event.get(name)) for name in selected)

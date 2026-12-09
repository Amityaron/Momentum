"""Historical rolling thresholds and volume/movement confirmation, without Y."""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

THRESHOLDS = ["qty_sum_q95_2h", "diff_q_low_2h", "diff_q_high_2h", "vwap_slope_q_low_2h", "vwap_slope_q_high_2h"]
SIGNAL_COLUMNS = ["vol_outlier", "diff_outlier_low", "diff_outlier_high", "diff_outlier", "vwap_slope_outlier_low", "vwap_slope_outlier_high", "vwap_slope_outlier", "z_outlier_low", "z_outlier_high", "z_outlier", "move_outlier", "move_outlier_reason"]
EVENT_COLUMNS = ["event_area", "event_volume_point", "event_confirm_point", "event_id", "event_start", "event_end", "event_volume_time", "event_confirm_time", "event_distance_minutes", "event_relation"]


@dataclass(frozen=True)
class OutlierSettings:
    rolling_window: str = "2h"
    closed: str = "left"
    volume_quantile: float = .95
    movement_quantiles: tuple[float, float] = (.01, .99)
    z_low: float = -2
    z_high: float = 2
    lookback_minutes: int = 3
    lookforward_minutes: int = 3
    ignore_current_minute: bool = True
    stage_dummy_confirmation: bool = False
    min_rows_per_date: int = 100
    price_offset_minutes: int = 2
    price_tolerance_minutes: int = 1

    def __post_init__(self) -> None:
        if self.closed != "left" or self.ignore_current_minute is not True or self.stage_dummy_confirmation is not False:
            raise ValueError("Only prior-only thresholds and confirmation excluding the current minute and Stage dummies are approved")
        if pd.Timedelta(self.rolling_window) <= pd.Timedelta(0):
            raise ValueError("Rolling window must be positive")
        if not 0 <= self.volume_quantile <= 1 or len(self.movement_quantiles) != 2 or not 0 <= self.movement_quantiles[0] < self.movement_quantiles[1] <= 1:
            raise ValueError("Invalid outlier quantiles")
        if not np.isfinite([self.z_low, self.z_high]).all() or self.z_low >= self.z_high:
            raise ValueError("Invalid z-score limits")
        if any(type(value) is not int or value < 1 for value in (self.lookback_minutes, self.lookforward_minutes, self.min_rows_per_date, self.price_offset_minutes, self.price_tolerance_minutes)):
            raise ValueError("Row counts and minute horizons must be positive integers")


def prepare_event_minutes(minutes: pd.DataFrame, settings: OutlierSettings) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {"security_key", "qty_sum", "price_1m", "diff", "z_score", "vwap_slope_1m"}
    if missing := required - set(minutes):
        raise ValueError(f"Missing event input columns: {sorted(missing)}")
    index = minutes.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is not None or index.hasnans or not index.is_unique or not index.is_monotonic_increasing or not index.equals(index.floor("min")):
        raise ValueError("Event input requires unique chronological timezone-naive minute timestamps")
    security = minutes["security_key"].astype("string")
    if minutes.empty or security.isna().any() or security.nunique() != 1 or not security.str.fullmatch(r"\d{8}").all():
        raise ValueError("Event input requires nonempty minutes for one normalized security")
    if set(THRESHOLDS + SIGNAL_COLUMNS + EVENT_COLUMNS) & set(minutes):
        raise ValueError("Event input already contains threshold or detection columns")
    for column in required - {"security_key"}:
        values = minutes[column]
        if not pd.api.types.is_numeric_dtype(values):
            raise ValueError(f"Event {column} must be numeric")
        numeric = values.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(numeric).any() or (np.isnan(numeric).any() and column != "vwap_slope_1m"):
            raise ValueError(f"Invalid nonfinite event input in {column}")
        if column in {"qty_sum", "price_1m"} and values.lt(0).any():
            raise ValueError(f"Negative event input in {column}")
    if "Y" in minutes and (minutes["Y"].isna().any() or not minutes["Y"].isin([-2, -1, 0, 1, 2]).all()):
        raise ValueError("Optional Y must contain complete valid offline labels")
    result = minutes.copy()
    dates = pd.Series(index.normalize(), index=index)
    if "target_date" in result:
        parsed = pd.to_datetime(result["target_date"], format="mixed")
        if (parsed.notna() & parsed.ne(dates)).any():
            raise ValueError("target_date disagrees with the minute timestamp")
        result["target_date"] = parsed
    else:
        result["target_date"] = dates
    result["time"] = index
    coverage = []
    for date, group in result.groupby(dates, sort=True):
        valid = group["target_date"].notna()
        eligible = int(valid.sum()) >= settings.min_rows_per_date
        coverage.append({"target_date": date, "input_rows": len(group), "valid_date_rows": int(valid.sum()), "date_retained": eligible, "slope_nan_rows": int(group.loc[valid, "vwap_slope_1m"].isna().sum()), "retained_rows": int(group.loc[valid, "vwap_slope_1m"].notna().sum()) if eligible else 0})
    coverage = pd.DataFrame(coverage)
    retained = coverage.loc[coverage["date_retained"], "target_date"]
    result = result.loc[result["target_date"].isin(retained) & result["vwap_slope_1m"].notna()].copy()
    result = result.sort_values(["target_date", "time"]).reset_index(drop=True)
    return result, coverage


def add_rolling_thresholds(frame: pd.DataFrame, settings: OutlierSettings) -> pd.DataFrame:
    parts = []
    low, high = settings.movement_quantiles
    for _, day in frame.groupby("target_date", sort=True):
        day = day.copy().sort_values("time").set_index("time", drop=False).sort_index()
        for output, column, quantile in zip(THRESHOLDS, ["qty_sum", "diff", "diff", "vwap_slope_1m", "vwap_slope_1m"], [settings.volume_quantile, low, high, low, high]):
            day[output] = day[column].rolling(settings.rolling_window, closed=settings.closed).quantile(quantile)
        for source in ("volume", "diff", "vwap_slope"):
            day[f"{source}_threshold_source"] = "rolling_2h"
        parts.append(day.reset_index(drop=True))
    if not parts:
        return frame.reindex(columns=[*frame.columns, *THRESHOLDS, "volume_threshold_source", "diff_threshold_source", "vwap_slope_threshold_source"])
    return pd.concat(parts).sort_values(["target_date", "time"]).reset_index(drop=True)


def add_signal_flags(day: pd.DataFrame, settings: OutlierSettings) -> pd.DataFrame:
    result = day.copy()
    result["vol_outlier"] = result["qty_sum"].ge(result["qty_sum_q95_2h"]).fillna(False)
    for prefix, column, lower, upper in (("diff", "diff", "diff_q_low_2h", "diff_q_high_2h"), ("vwap_slope", "vwap_slope_1m", "vwap_slope_q_low_2h", "vwap_slope_q_high_2h")):
        result[f"{prefix}_outlier_low"] = result[column].le(result[lower]).fillna(False)
        result[f"{prefix}_outlier_high"] = result[column].ge(result[upper]).fillna(False)
        result[f"{prefix}_outlier"] = result[f"{prefix}_outlier_low"] | result[f"{prefix}_outlier_high"]
    result["z_outlier_low"] = result["z_score"].le(settings.z_low)
    result["z_outlier_high"] = result["z_score"].ge(settings.z_high)
    result["z_outlier"] = result["z_outlier_low"] | result["z_outlier_high"]
    result["move_outlier"] = result["diff_outlier"] | result["z_outlier"] | result["vwap_slope_outlier"]
    result["move_outlier_reason"] = ""
    for flag, text in (("diff_outlier", "diff|"), ("z_outlier", "z|"), ("vwap_slope_outlier", "vwap_slope|")):
        result.loc[result[flag], "move_outlier_reason"] += text
    result["move_outlier_reason"] = result["move_outlier_reason"].str.rstrip("|")
    return result


def confirm_one_day(frame: pd.DataFrame, settings: OutlierSettings) -> tuple[pd.DataFrame, pd.DataFrame]:
    day = add_signal_flags(frame.copy().sort_values("time").reset_index(drop=True), settings)
    for column in ("event_area", "event_volume_point", "event_confirm_point"):
        day[column] = False
    for column in ("event_id", "event_distance_minutes"):
        day[column] = np.nan
    for column in ("event_start", "event_end", "event_volume_time", "event_confirm_time"):
        day[column] = pd.NaT
    day["event_relation"] = None
    ledger = []
    event_id = 0
    movement_times = day.loc[day["move_outlier"], "time"]
    minute = pd.Timedelta(minutes=1)
    for volume_time in day.loc[day["vol_outlier"], "time"]:
        backward = movement_times.loc[movement_times.ge(volume_time - pd.Timedelta(minutes=settings.lookback_minutes)) & movement_times.le(volume_time - minute)]
        forward = movement_times.loc[movement_times.ge(volume_time + minute) & movement_times.le(volume_time + pd.Timedelta(minutes=settings.lookforward_minutes))]
        choices = []
        if not backward.empty:
            choices.append((volume_time - backward.iloc[-1], backward.iloc[-1], "move_before_volume"))
        if not forward.empty:
            choices.append((forward.iloc[0] - volume_time, forward.iloc[0], "move_after_volume"))
        audit = {"security_key": day["security_key"].iloc[0], "target_date": day["target_date"].iloc[0], "volume_time": volume_time, "backward_candidate_time": backward.iloc[-1] if len(backward) else pd.NaT, "forward_candidate_time": forward.iloc[0] if len(forward) else pd.NaT, "confirmed": bool(choices), "candidate_event_id": np.nan, "confirm_time": pd.NaT, "overwritten_existing_rows": 0}
        if choices:
            distance, confirm_time, relation = sorted(choices, key=lambda item: item[0])[0]
            start, end = min(volume_time, confirm_time), max(volume_time, confirm_time)
            mask = day["time"].between(start, end)
            event_id += 1
            audit.update(candidate_event_id=event_id, confirm_time=confirm_time, overwritten_existing_rows=int(day.loc[mask, "event_id"].notna().sum()))
            for column, value in {"event_area": True, "event_id": event_id, "event_start": start, "event_end": end, "event_volume_time": volume_time, "event_confirm_time": confirm_time, "event_distance_minutes": distance.total_seconds() / 60, "event_relation": relation}.items():
                day.loc[mask, column] = value
            day.loc[day["time"].eq(volume_time), "event_volume_point"] = True
            day.loc[day["time"].eq(confirm_time), "event_confirm_point"] = True
        ledger.append(audit)
    audit = pd.DataFrame(ledger, columns=["security_key", "target_date", "volume_time", "backward_candidate_time", "forward_candidate_time", "confirmed", "candidate_event_id", "confirm_time", "overwritten_existing_rows"])
    surviving = day["event_id"].value_counts()
    audit["surviving_area_rows"] = audit["candidate_event_id"].map(surviving).fillna(0).astype(int)
    audit["fully_overwritten"] = audit["confirmed"] & audit["surviving_area_rows"].eq(0)
    return day, audit


def detect_outliers(minutes: pd.DataFrame, settings: OutlierSettings | None = None, debug_sink: Callable | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    settings = settings or OutlierSettings()
    prepared, coverage = prepare_event_minutes(minutes, settings)
    thresholds = add_rolling_thresholds(prepared, settings)
    parts, candidates = [], []
    for _, day in thresholds.groupby("target_date", sort=True):
        result, ledger = confirm_one_day(day, settings)
        parts.append(result)
        if not ledger.empty:
            candidates.append(ledger)
    rows = pd.concat(parts).sort_values(["target_date", "time"]).reset_index(drop=True) if parts else thresholds.reindex(columns=[*thresholds.columns, *SIGNAL_COLUMNS, *EVENT_COLUMNS])
    ledger = pd.concat(candidates, ignore_index=True) if candidates else pd.DataFrame(columns=["security_key", "target_date", "volume_time", "confirmed", "candidate_event_id", "confirm_time", "surviving_area_rows", "fully_overwritten"])
    if debug_sink is not None:
        for name, frame in (("rolling_thresholds", thresholds), ("event_candidates", ledger), ("event_area_rows", rows.loc[rows["event_area"].eq(True)])):
            debug_sink(name, frame)
    return rows, ledger, coverage

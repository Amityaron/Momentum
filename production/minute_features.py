"""Historical minute mathematics, independent of files, Book stages, and Y."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from typing import Callable

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "pct_change", "count_U", "count_D", "diff", "z_score", "price_diff_1m",
    "price_1m", "vwap_rolling_1h", "vwap_1m", "vwap_slope_1m", "qty_sum",
    "value_sum", "deals_count",
]
DebugSink = Callable[[str, pd.DataFrame], None]


@dataclass(frozen=True)
class MinuteSettings:
    rule_change_date: str = "2026-01-01"
    before_weekdays: tuple[int, ...] = (6, 0, 1, 2, 3)
    before_start: str = "10:20"
    before_end: str = "17:00"
    after_weekdays: tuple[int, ...] = (0, 1, 2, 3)
    after_start: str = "10:20"
    after_end: str = "17:00"
    friday_start: str = "10:20"
    friday_end: str = "13:30"
    rolling_vwap_rows: int = 60
    rolling_vwap_min_periods: int = 60
    z_score_mode: str = "legacy_full_dataset"
    trade_order: str = "legacy"

    def __post_init__(self) -> None:
        change = pd.Timestamp(self.rule_change_date)
        if pd.isna(change) or change.tzinfo is not None or change != change.normalize():
            raise ValueError("Rule change must be a timezone-naive date")
        for prefix in ("before", "after", "friday"):
            if time.fromisoformat(getattr(self, f"{prefix}_start")) > time.fromisoformat(getattr(self, f"{prefix}_end")):
                raise ValueError("Session start must not exceed end")
        for weekdays in (self.before_weekdays, self.after_weekdays):
            if not weekdays or len(set(weekdays)) != len(weekdays) or any(type(day) is not int or not 0 <= day <= 6 for day in weekdays):
                raise ValueError("Weekdays must be unique integers from zero to six")
        if 4 in self.after_weekdays:
            raise ValueError("Friday has its own session after the rule change")
        if any(type(value) is not int or value < 1 for value in (self.rolling_vwap_rows, self.rolling_vwap_min_periods)) or self.rolling_vwap_min_periods > self.rolling_vwap_rows:
            raise ValueError("Rolling periods must be positive integers with min_periods <= rows")
        if self.z_score_mode != 'legacy_full_dataset':
            raise ValueError('Only the approved historical full-dataset z-score is implemented')
        if self.trade_order not in {'legacy','time_then_id'}:
            raise ValueError('Unknown trade_order')


def _validate_deals(deals: pd.DataFrame) -> None:
    required = {"created_at", "price", "qty", "jumbo", "security_key", "source_id_key"}
    if missing := required - set(deals):
        raise ValueError(f"Missing minute input columns: {sorted(missing)}")
    if deals.empty:
        raise ValueError("No Deals available for minute features")
    timestamps = deals["created_at"]
    if not pd.api.types.is_datetime64_dtype(timestamps) or timestamps.isna().any():
        raise ValueError("created_at must contain valid timezone-naive timestamps")
    if not timestamps.is_monotonic_increasing:
        raise ValueError("Minute input must be chronological, preserving source order for ties")
    if deals["security_key"].isna().any() or deals["security_key"].nunique() != 1 or not deals["security_key"].astype("string").str.fullmatch(r"\d{8}").all():
        raise ValueError("Minute input must contain exactly one normalized security")
    if deals["source_id_key"].isna().any() or deals["source_id_key"].duplicated().any():
        raise ValueError("Minute input source IDs must be present and unique")
    for column in ("price", "qty", "jumbo"):
        values = deals[column]
        if not pd.api.types.is_numeric_dtype(values) or not np.isfinite(values.to_numpy(dtype=float)).all() or values.lt(0).any():
            raise ValueError(f"{column} must contain finite nonnegative numbers")
        if column != "price" and values.mod(1).ne(0).any():
            raise ValueError(f"{column} must contain integers")


def filter_trading_hours(deals: pd.DataFrame, settings: MinuteSettings) -> pd.DataFrame:
    """Keep inclusive clock boundaries using the legacy date-specific weekdays."""
    dates = deals["created_at"].dt.normalize()
    weekdays = deals["created_at"].dt.weekday
    clock = deals["created_at"].dt.time
    before = dates.lt(pd.Timestamp(settings.rule_change_date))
    def during(start: str, end: str) -> pd.Series:
        return clock.ge(time.fromisoformat(start)) & clock.le(time.fromisoformat(end))
    mask = (
        (before & weekdays.isin(settings.before_weekdays) & during(settings.before_start, settings.before_end))
        | (~before & weekdays.isin(settings.after_weekdays) & during(settings.after_start, settings.after_end))
        | (~before & weekdays.eq(4) & during(settings.friday_start, settings.friday_end))
    )
    result = deals.loc[mask].copy()
    result["target_date"] = dates.loc[mask]
    return result


def _aggregate_minutes(trades: pd.DataFrame, *, stable: bool = False) -> pd.DataFrame:
    indexed = trades.set_index('created_at')
    if not stable:
        indexed = indexed.sort_index()
    minute = indexed.resample("1min").agg(
        qty_sum=("qty", "sum"), value_sum=("Vpt", "sum"),
        deals_count=("price", "count"), count_U=("U", "sum"),
        count_D=("D", "sum"), price_1m=("price", "last"),
    )
    return minute.loc[minute["qty_sum"].ne(0)].copy()


def _derive_features(minute: pd.DataFrame, day_open: pd.Series, settings: MinuteSettings) -> tuple[pd.DataFrame, dict]:
    dates = minute.index.normalize()
    minute["diff"] = minute["count_U"] - minute["count_D"]
    minute["vwap_1m"] = minute["value_sum"] / minute["qty_sum"]
    minute["price_diff_1m"] = minute.groupby(dates)["price_1m"].diff()
    mean = minute["price_diff_1m"].mean()
    std = minute["price_diff_1m"].std()
    minute["z_score"] = 0 if pd.isna(std) or std == 0 else (minute["price_diff_1m"] - mean) / std
    minute["z_score"] = minute["z_score"].replace([np.inf, -np.inf], np.nan).fillna(0)
    minute["vwap_slope_1m"] = minute.groupby(dates)["vwap_1m"].diff()
    minute["pct_change"] = minute["price_1m"] / dates.map(day_open) - 1
    grouped = minute.groupby(dates)
    rolling = dict(window=settings.rolling_vwap_rows, min_periods=settings.rolling_vwap_min_periods)
    value = grouped["value_sum"].rolling(**rolling).sum().reset_index(level=0, drop=True)
    qty = grouped["qty_sum"].rolling(**rolling).sum().reset_index(level=0, drop=True)
    minute["vwap_rolling_1h"] = value / qty
    return minute, {"price_diff_mean": None if pd.isna(mean) else float(mean), "price_diff_std_ddof1": None if pd.isna(std) else float(std)}


def calculate_minute_features(deals: pd.DataFrame, settings: MinuteSettings | None = None, debug_sink: DebugSink | None = None) -> pd.DataFrame:
    """Return one security per minute, indexed by created_at, without Stage or Y.

    Active ordering uses timestamp then numeric source ID. The legacy ordering
    remains available for frozen reference comparisons.
    Date selection happens before this call. Full-dataset z-score is historical.
    """
    settings = settings or MinuteSettings()
    _validate_deals(deals)
    trades = deals.loc[deals["jumbo"].eq(0)].copy()
    # Reader numerics may use nullable pandas dtypes. Legacy NaN comparisons
    # require ordinary float prices, with integer quantities preserved exactly.
    trades["price"] = trades["price"].astype("float64")
    trades["qty"] = trades["qty"].astype("int64")
    if settings.trade_order == 'time_then_id':
        ids = trades['source_id_key'].astype('string')
        if not ids.str.fullmatch(r'[0-9]+').fillna(False).all():
            raise ValueError('time_then_id requires numeric source IDs')
        trades = trades.sort_values(['created_at','source_id_key'],kind='stable',
            key=lambda values:values.map(int) if values.name=='source_id_key' else values).reset_index(drop=True)
    else:
        trades = trades.sort_values('created_at').reset_index(drop=True)
    trades = filter_trading_hours(trades, settings)
    if trades.empty:
        raise ValueError("No Deals left after jumbo and trading-session filters")
    trades["Vpt"] = trades["price"] * trades["qty"]
    changes = trades.groupby("target_date")["price"].diff()
    trades["U"] = changes.gt(0).astype(int)
    # Store positive down-count flags. Their sum equals the legacy count of -1.
    trades["D"] = changes.lt(0).astype(int)
    if debug_sink is not None:
        debug_sink("eligible_deals", trades.copy())
    minute = _aggregate_minutes(trades,stable=settings.trade_order=='time_then_id')
    if minute.empty:
        raise ValueError("No nonzero-quantity minute bars were created")
    if debug_sink is not None:
        debug_sink("minute_aggregates", minute.reset_index())
    minute, statistics = _derive_features(minute, trades.groupby("target_date")["price"].first(), settings)
    result = minute[FEATURE_COLUMNS].copy()
    result.insert(0, "security_key", str(deals["security_key"].iloc[0]))
    result.index.name = "created_at"
    result.attrs["minute_features"] = {
        "input_rows": len(deals), "jumbo_excluded_rows": int(deals["jumbo"].ne(0).sum()),
        "eligible_trade_rows": len(trades), "session_excluded_rows": int(deals["jumbo"].eq(0).sum()) - len(trades),
        "output_rows": len(result), "trading_dates": int(result.index.normalize().nunique()),
        "z_score_mode": settings.z_score_mode,
        "trade_order": settings.trade_order,
        "future_dependent_columns": ["z_score"],
        "rolling_window_unit": "observed nonzero-quantity bars per date", **statistics,
    }
    if debug_sink is not None:
        debug_sink("minute_features", result.reset_index())
    return result

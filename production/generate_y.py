"""Offline daily labels. These outputs are research targets, never live inputs."""
from typing import Callable

import numpy as np
import pandas as pd

from production.trend_windows import LabelSettings, adjust_windows_to_extreme, search_trend_windows, select_best_windows
from production.label_tail import LABEL_POLICY, extend_extreme_labels

LABEL_COLUMNS = ["Y", "target_date", "f1_flag", "f2_flag"]
DebugSink = Callable[[str, pd.DataFrame], None]


def validate_minutes(minutes: pd.DataFrame) -> None:
    required = {"security_key", "vwap_1m", "qty_sum", "deals_count", "count_U", "count_D", "vwap_slope_1m", "z_score", "diff"}
    if missing := required - set(minutes):
        raise ValueError(f"Missing offline-label input columns: {sorted(missing)}")
    if minutes.empty:
        raise ValueError("No minutes available for offline labeling")
    if not isinstance(minutes.index, pd.DatetimeIndex) or minutes.index.tz is not None or minutes.index.hasnans or not minutes.index.is_unique or not minutes.index.is_monotonic_increasing or not minutes.index.equals(minutes.index.floor("min")):
        raise ValueError("Offline input must have unique chronological timezone-naive minute timestamps")
    security = minutes["security_key"].astype("string")
    if security.isna().any() or security.nunique() != 1 or not security.str.fullmatch(r"\d{8}").all():
        raise ValueError("Offline labeling requires one normalized security")
    if set(LABEL_COLUMNS) & set(minutes):
        raise ValueError("Offline input already contains label columns")
    for column in required - {"security_key"}:
        values = minutes[column]
        if not pd.api.types.is_numeric_dtype(values):
            raise ValueError(f"Offline {column} must be numeric")
        numeric = values.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(numeric).any() or (np.isnan(numeric).any() and column != "vwap_slope_1m"):
            raise ValueError(f"Offline {column} contains invalid nonfinite values")
        if column in {"qty_sum", "deals_count", "count_U", "count_D", "vwap_1m"} and values.lt(0).any():
            raise ValueError(f"Offline {column} must be nonnegative")


def marker_points(day: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    quantity = day["qty_sum"].gt(day["qty_sum"].quantile(.7))
    up = day["count_U"].ge(day["count_U"].quantile(.9)) & day["vwap_slope_1m"].ge(day["vwap_slope_1m"].quantile(.9)) & quantity & day["z_score"].ge(1) & day["diff"].ge(day["diff"].quantile(.95))
    down = day["count_D"].ge(day["count_D"].quantile(.9)) & day["vwap_slope_1m"].le(day["vwap_slope_1m"].quantile(.1)) & quantity & day["z_score"].le(-1) & day["diff"].le(day["diff"].quantile(.05))
    return day.loc[up].copy(), day.loc[down].copy()


def add_marker_counts(windows: pd.DataFrame, first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    result = windows.copy()
    if result.empty:
        return result
    for name, markers in (("f1_count", first), ("f2_count", second)):
        result[name] = [int(((markers.index >= row["window_start"]) & (markers.index <= row["window_end"])).sum()) for _, row in result.iterrows()]
    result["f_total"] = result["f1_count"] + result["f2_count"]
    return result


def fill_window_gaps(windows: pd.DataFrame, day: pd.DataFrame) -> pd.DataFrame:
    if windows.empty:
        return pd.DataFrame([{"window_start": day.index.min(), "window_end": day.index.max(), "trend": "no significant trend"}])
    ordered = windows.sort_values("window_start").reset_index(drop=True)
    rows = []
    def gap(source: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> dict:
        row = source.to_dict()
        row.update(window_start=start, window_end=end, trend="no significant trend")
        return row
    minute = pd.Timedelta(minutes=1)
    if day.index.min() < ordered.iloc[0]["window_start"]:
        rows.append(gap(ordered.iloc[0], day.index.min(), ordered.iloc[0]["window_start"] - minute))
    for position in range(len(ordered) - 1):
        current, following = ordered.iloc[position], ordered.iloc[position + 1]
        rows.append(current.to_dict())
        if following["window_start"] - current["window_end"] > minute:
            rows.append(gap(current, current["window_end"] + minute, following["window_start"] - minute))
    rows.append(ordered.iloc[-1].to_dict())
    if ordered["window_end"].max() < day.index.max():
        rows.append(gap(ordered.iloc[-1], ordered["window_end"].max() + minute, day.index.max()))
    return pd.DataFrame(rows).sort_values("window_start").reset_index(drop=True)


def assign_daily_labels(day: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Preserve inclusive assignments and later-write conflict precedence."""
    result = day.copy()
    result["Y"] = np.nan
    ten = pd.Timedelta(minutes=10)
    ordered = windows.sort_values("window_start").reset_index(drop=True)
    def assign(start: pd.Timestamp, end: pd.Timestamp, value: int) -> None:
        if pd.notna(start) and pd.notna(end) and end >= start:
            result.loc[(result.index >= start) & (result.index <= end), "Y"] = value
    def value(trend: str, magnitude: int) -> int:
        return magnitude if trend == "increasing" else -magnitude if trend == "decreasing" else 0
    for position, row in ordered.iterrows():
        start = row["window_start"]
        limit = ordered.iloc[position + 1]["window_start"] if position + 1 < len(ordered) else row["window_end"]
        end = min(start + ten, limit - ten)
        assign(start - ten, end, value(row["trend"], 2))
        if end == start + ten:
            assign(start + ten, limit - ten, value(row["trend"], 1))
    if len(ordered):
        assign(day.index.max() - ten, day.index.max(), 0)
    result["Y"] = result["Y"].fillna(0)
    return result


def label_one_day(day: pd.DataFrame, settings: LabelSettings, debug_sink: DebugSink | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    date = day.index[0].date()
    if len(day) < settings.min_periods:
        result = day.copy()
        result["Y"] = 0
        return result, pd.DataFrame(), {"date": date, "status": "not_enough_rows_Y_set_to_0", "minute_rows": len(day), "best_windows": 0}
    first, second = marker_points(day)
    candidates = search_trend_windows(day, settings)
    original = select_best_windows(candidates, settings.top_n_windows)
    adjusted = adjust_windows_to_extreme(original, day, settings.min_adjusted_window_points) if settings.adjust_end_to_extreme else original.copy()
    counted = add_marker_counts(adjusted, first, second)
    filled = fill_window_gaps(counted, day)
    result = assign_daily_labels(day, filled)
    original_y = result["Y"].copy()
    result["Y"] = extend_extreme_labels(original_y)
    result["target_date"] = date
    result["f1_flag"] = result.index.isin(first.index).astype(int)
    result["f2_flag"] = result.index.isin(second.index).astype(int)
    filled["target_date"] = date
    summary = {"date": date, "status": "no_significant_trend_sections" if candidates.empty else "ok", "minute_rows": len(result), "f1_points": len(first), "f2_points": len(second), "trend_sections": len(candidates), "best_windows_before_adjustment": len(original), "best_windows_before_gap_fill": len(adjusted), "adjustment_applied_count": int(adjusted["adjustment_applied"].sum()) if "adjustment_applied" in adjusted else 0, "windows_after_gap_fill": len(filled), "Y_nan_count": int(result["Y"].isna().sum())}
    summary.update(label_policy=LABEL_POLICY, Y_extended_rows=int(result["Y"].ne(original_y).sum()))
    if debug_sink is not None:
        for name, frame in (("trend_candidates", candidates), ("selected_windows", original), ("adjusted_windows", counted), ("filled_windows", filled)):
            snapshot = frame.copy()
            snapshot["target_date"] = date
            debug_sink(name, snapshot)
    return result, filled, summary


def generate_offline_y(minutes: pd.DataFrame, settings: LabelSettings | None = None, debug_sink: DebugSink | None = None, progress: Callable[[dict], None] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return labeled minutes, filled windows, and daily summaries, offline only."""
    validate_minutes(minutes)
    settings = settings or LabelSettings()
    parts, windows, summaries = [], [], []
    for _, day in minutes.groupby(minutes.index.normalize(), sort=True):
        labeled, filled, summary = label_one_day(day, settings, debug_sink)
        parts.append(labeled)
        if not filled.empty:
            windows.append(filled)
        summaries.append(summary)
        if progress is not None:
            progress(summary)
    result = pd.concat(parts).sort_index()
    # Legacy short-day early returns omit marker/date metadata. Preserve blanks.
    for column in LABEL_COLUMNS:
        if column not in result:
            result[column] = np.nan
    result.attrs["offline_y"] = {"offline_only": True, "input_rows": len(minutes), "output_rows": len(result), "trading_dates": len(summaries), "future_dependent_columns": LABEL_COLUMNS}
    result.attrs["offline_y"]["label_policy"] = LABEL_POLICY
    return result, pd.concat(windows, ignore_index=True) if windows else pd.DataFrame(), pd.DataFrame(summaries)

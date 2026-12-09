"""Offline Kendall search, non-overlapping ranking, and extreme adjustment."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import kendalltau


@dataclass(frozen=True)
class LabelSettings:
    min_periods: int = 25
    max_periods: int = 100
    alpha: float = 0.05
    min_abs_tau: float = 0.35
    min_abs_change_pct: float = 0.3
    top_n_windows: int = 10
    adjust_end_to_extreme: bool = True
    min_adjusted_window_points: int = 15

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 1 for value in (self.min_periods, self.max_periods, self.top_n_windows, self.min_adjusted_window_points)) or self.min_periods < 2 or self.max_periods < self.min_periods:
            raise ValueError("Window sizes must be positive integers with 2 <= min <= max")
        if not 0 < self.alpha <= 1 or not 0 <= self.min_abs_tau <= 1 or not np.isfinite(self.min_abs_change_pct) or self.min_abs_change_pct < 0:
            raise ValueError("Invalid significance, tau, or percent-change threshold")
        if type(self.adjust_end_to_extreme) is not bool:
            raise ValueError("Extreme adjustment must be a boolean")


def search_trend_windows(day: pd.DataFrame, settings: LabelSettings) -> pd.DataFrame:
    """Evaluate the same observed-row windows as the frozen scalar SciPy loop."""
    prices = day["vwap_1m"].to_numpy(dtype=float)
    prefixes = {name: np.concatenate(([0], day[name].to_numpy().cumsum())) for name in ("deals_count", "qty_sum") if pd.api.types.is_integer_dtype(day[name])}
    def total(name: str, start: int, size: int):
        return prefixes[name][start + size] - prefixes[name][start] if name in prefixes else day[name].iloc[start:start + size].sum()
    rows = []
    for size in range(settings.min_periods, min(settings.max_periods, len(day)) + 1):
        windows = np.lib.stride_tricks.sliding_window_view(prices, size)
        # Unique increasing timestamps have the same ranks as these positions.
        result = kendalltau(np.arange(size)[None, :], windows, axis=1, nan_policy="omit")
        tau, p_values = np.atleast_1d(result.statistic), np.atleast_1d(result.pvalue)
        for start, (score, p_value) in enumerate(zip(tau, p_values)):
            first, last = prices[start], prices[start + size - 1]
            change_pct = (last / first - 1) * 100 if first != 0 else np.nan
            valid = p_value < settings.alpha and abs(score) >= settings.min_abs_tau and abs(change_pct) >= settings.min_abs_change_pct and score != 0
            if not valid or not ((score > 0 and change_pct > 0) or (score < 0 and change_pct < 0)):
                continue
            rows.append({"window_start": day.index[start], "window_end": day.index[start + size - 1], "start_idx": start, "end_idx": start + size - 1, "window_size": size, "n_points": size, "tau": score, "p_value": p_value, "mk_score": score, "trend": "increasing" if score > 0 else "decreasing", "start_vwap": first, "end_vwap": last, "change": last - first, "change_pct": change_pct, "deals_count": total("deals_count", start, size), "total_qty": total("qty_sum", start, size)})
    if not rows:
        return pd.DataFrame()
    # Restore the original start-major insertion order before its stable tie sort.
    result = pd.DataFrame(rows).sort_values(["start_idx", "window_size"]).reset_index(drop=True)
    return result.sort_values(["p_value", "window_size"], ascending=[True, False]).reset_index(drop=True)


def select_best_windows(trends: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    if trends.empty:
        return trends.copy()
    ranked = trends.copy()
    ranked["abs_tau"] = ranked["tau"].abs()
    ranked = ranked.sort_values(["p_value", "abs_tau", "window_size"], ascending=[True, False, False]).reset_index(drop=True)
    selected = []
    for _, row in ranked.iterrows():
        if all(row["window_end"] < other["window_start"] or row["window_start"] > other["window_end"] for other in selected):
            selected.append(row)
        if len(selected) >= top_n:
            break
    return pd.DataFrame(selected).reset_index(drop=True)


def adjust_windows_to_extreme(best: pd.DataFrame, day: pd.DataFrame, min_points: int = 15) -> pd.DataFrame:
    """Shorten to the first local extreme, preserving original statistical scores."""
    if best.empty:
        return best.copy()
    rows = []
    positions = {timestamp: position for position, timestamp in enumerate(day.index)}
    for _, source in best.iterrows():
        row = source.to_dict()
        for name in ("window_start", "window_end", "window_size", "n_points", "end_vwap", "change", "change_pct", "deals_count", "total_qty"):
            row[f"original_{name}"] = row.get(name, np.nan)
        row.update(adjustment_applied=False, adjustment_reason="not_adjusted", adjust_price_col="vwap_1m")
        window = day.loc[row["window_start"]:row["window_end"]]
        extreme = window["vwap_1m"].idxmax() if row["trend"] == "increasing" else window["vwap_1m"].idxmin()
        adjusted = window.loc[:extreme]
        if len(adjusted) < min_points:
            row["adjustment_reason"] = f"adjusted_window_too_short_keep_original_{len(adjusted)}_points"
            rows.append(row)
            continue
        first, last = adjusted["vwap_1m"].iloc[0], adjusted["vwap_1m"].iloc[-1]
        change = last - first
        change_pct = (last / first - 1) * 100 if first != 0 else pd.NA
        row.update(window_end=extreme, end_idx=positions[extreme], window_size=len(adjusted), n_points=len(adjusted), end_vwap=last, change=change, change_pct=change_pct, deals_count=adjusted["deals_count"].sum(), total_qty=adjusted["qty_sum"].sum(), adjustment_applied=True, adjustment_reason="adjusted_to_local_max" if row["trend"] == "increasing" else "adjusted_to_local_min", adjusted_window_start=row["window_start"], adjusted_window_end=extreme, adjusted_window_size=len(adjusted), adjusted_start_value=first, adjusted_end_value=last, adjusted_change=change, adjusted_change_pct=change_pct)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("window_start").reset_index(drop=True)

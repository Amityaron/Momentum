"""Historical Book features and Stage classification, independent of file access.

Formulas follow legacy/Book_Stage_original.py. Stage B diagnostics intentionally
retain full-block information and next-record durations. They are not live inputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time
import logging
from typing import Callable

import numpy as np
import pandas as pd

from production.stage_clock import TradingClockSettings

LOGGER = logging.getLogger(__name__)
DebugSink = Callable[[str, pd.DataFrame], None]
LEVEL_COLUMNS = tuple(
    f"{side}_{field}_{level}"
    for side in ("bid", "ask")
    for field in ("price", "quantity")
    for level in range(1, 6)
)
DISTANCES = ("distance_bid", "distance_ask", "distance_bid_hat", "distance_ask_hat")
THRESHOLDS = (
    "rolling_distance_bid_q2", "rolling_distance_ask_q2",
    "rolling_distance_bid_hat_q25", "rolling_distance_ask_hat_q25",
)
DATE_COLUMNS = ("prediction_start", "prediction_end", "rolling_train_start", "rolling_train_end")


@dataclass(frozen=True)
class BookStageSettings:
    history_mode: str = "legacy_blocks"
    rolling_minutes: int = 120
    calendar: TradingClockSettings = field(default_factory=TradingClockSettings)
    history_days: int = 3
    prediction_hours: int = 2
    prediction_day_start: str = "10:10"
    book_after: str = "10:10"
    active_phase: str = "T"
    active_status: str = "A"
    distance_quantile: float = 0.02
    distance_hat_quantile: float = 0.25
    interval_amounts: tuple[int, ...] = (50000, 100000, 160000, 200000)

    def __post_init__(self) -> None:
        if self.history_mode not in {"legacy_blocks", "rolling_trading"}:
            raise ValueError("Unknown Stage history mode")
        if type(self.rolling_minutes) is not int or self.rolling_minutes < 1:
            raise ValueError("Stage rolling_minutes must be a positive integer")
        for name in ("history_days", "prediction_hours"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("prediction_day_start", "book_after"):
            if time.fromisoformat(getattr(self, name)).tzinfo is not None:
                raise ValueError("Book clocks must be timezone-naive")
        for value in (self.distance_quantile, self.distance_hat_quantile):
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Quantiles must be finite values between zero and one")
        if not self.interval_amounts or len(set(self.interval_amounts)) != len(self.interval_amounts):
            raise ValueError("interval_amounts must be nonempty and unique")
        if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 or value % 1000 for value in self.interval_amounts):
            raise ValueError("Interval amounts must be positive integer multiples of 1000")


def _validate_identity(books: pd.DataFrame) -> None:
    required = {"id", "source_id_key", "security_key", "created_at"}
    missing = sorted(required - set(books.columns))
    if missing:
        raise ValueError(f"Book Stage input is missing columns: {missing}")
    timestamps = books["created_at"]
    if not pd.api.types.is_datetime64_dtype(timestamps.dtype) or timestamps.isna().any():
        raise ValueError("created_at must contain valid timezone-naive datetime64 timestamps")
    security = books["security_key"].astype("string")
    identifiers = books["source_id_key"].astype("string")
    if not security.str.fullmatch(r"\d{8}").fillna(False).all() or security.eq("00000000").any():
        raise ValueError("security_key must contain normalized positive eight-digit identifiers")
    if security.nunique() > 1:
        raise ValueError("Process one security per Book Stage call")
    if not identifiers.str.fullmatch(r"[1-9]\d*").fillna(False).all() or identifiers.duplicated().any() or books["id"].isna().any():
        raise ValueError("Book Stage source identifiers must be valid and unique")


def _validate_books(books: pd.DataFrame) -> pd.DataFrame:
    _validate_identity(books)
    missing = sorted({"trading_phase", "security_status", *LEVEL_COLUMNS} - set(books.columns))
    if missing:
        raise ValueError(f"Book Stage input is missing columns: {missing}")
    result = books.copy()
    for column in LEVEL_COLUMNS:
        values = pd.to_numeric(result[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{column} must contain finite nonnegative values")
        if "quantity" in column and np.mod(values, 1).any():
            raise ValueError(f"{column} must contain integral quantities")
        result[column] = values
    return result.sort_values("created_at", kind="stable").reset_index(drop=True)


def _depth_price(prices: np.ndarray, quantities: np.ndarray, money: float | np.ndarray) -> np.ndarray:
    """Same five-level budget fill, partial quantity and 0.05 cutoff as f_bid/f_ask."""
    target = np.broadcast_to(np.asarray(money, dtype=float), len(prices)) * 100
    if not np.isfinite(target).all() or (target < 0).any():
        raise ValueError("Money amounts must be finite and nonnegative")
    value, quantity = np.zeros(len(prices)), np.zeros(len(prices))
    active = np.ones(len(prices), dtype=bool)
    for level in range(5):
        price, qty = prices[:, level], quantities[:, level]
        level_value = price * qty
        full = active & (value + level_value <= target)
        partial = active & ~full
        value[full] += level_value[full]
        quantity[full] += qty[full]
        partial_qty = (target[partial] - value[partial]) / price[partial]
        value[partial] += partial_qty * price[partial]
        quantity[partial] += partial_qty
        active[partial] = False
    valid = (quantity != 0) & (np.abs(target - value) <= 0.05)
    return np.divide(value, quantity, out=np.full(len(prices), np.nan), where=valid)


def depth_weighted_price(books: pd.DataFrame, side: str, money: float | np.ndarray) -> pd.Series:
    """Return the budget-filled price in raw price units, not shekels."""
    if side not in ("bid", "ask"):
        raise ValueError("side must be bid or ask")
    prices = books[[f"{side}_price_{i}" for i in range(1, 6)]].to_numpy(dtype=float)
    quantities = books[[f"{side}_quantity_{i}" for i in range(1, 6)]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or not np.isfinite(quantities).all() or (prices < 0).any() or (quantities < 0).any():
        raise ValueError("Depth prices and quantities must be finite and nonnegative")
    return pd.Series(_depth_price(prices, quantities, money), index=books.index, dtype=float)


def _legacy_round(values: np.ndarray | pd.Series) -> np.ndarray:
    return np.fromiter((round(float(value), 2) for value in values), dtype=float, count=len(values))


def _side_features(books: pd.DataFrame, side: str, amounts: tuple[int, ...]) -> dict[int, pd.Series]:
    for level in range(1, 6):
        books[f"V_{side}_{level}"] = books[f"{side}_price_{level}"] * books[f"{side}_quantity_{level}"] / 100
    volumes = [f"V_{side}_{i}" for i in range(1, 6)]
    books[f"{side}_agg"] = books[volumes].sum(axis=1, min_count=5) / 1000
    products = [books[f"{side}_price_{i}"] * books[f"{side}_quantity_{i}"] for i in range(1, 6)]
    quantities = [books[f"{side}_quantity_{i}"] for i in range(1, 6)]
    numerator = products[0] + products[1] + products[2] + products[3] + products[4]
    denominator = quantities[0] + quantities[1] + quantities[2] + quantities[3] + quantities[4]
    with np.errstate(divide="ignore", invalid="ignore"):
        weighted = numerator / denominator
        spread = books[f"{side}_price_1"] / weighted - 1 if side == "bid" else weighted / books[f"{side}_price_1"] - 1
    books[f"{side}_weighted_price"] = weighted
    books[f"{side}_spread"] = (spread * 100).round(2)
    prices = {amount: depth_weighted_price(books, side, amount) for amount in dict.fromkeys((2000, 10000, *amounts))}
    for amount in amounts:
        ratio = prices[2000] / prices[amount] if side == "bid" else prices[amount] / prices[2000]
        books[f"{side}_interval_{amount // 1000}K"] = _legacy_round((ratio - 1) * 100)
    return prices


def calculate_book_features(books: pd.DataFrame, settings: BookStageSettings | None = None) -> pd.DataFrame:
    """Validate, apply legacy eligibility rules and calculate historical features."""
    settings = settings or BookStageSettings()
    data = _validate_books(books)
    eligible = data["trading_phase"].eq(settings.active_phase) & data["security_status"].eq(settings.active_status)
    eligible &= data["created_at"].dt.time.gt(time.fromisoformat(settings.book_after))
    data = data.loc[eligible].reset_index(drop=True)
    bid = _side_features(data, "bid", settings.interval_amounts)
    ask = _side_features(data, "ask", settings.interval_amounts)
    cross = _legacy_round((ask[10000] / bid[2000] - 1) * 100)
    cross[ask[10000].lt(bid[10000]).to_numpy()] = np.nan
    data["interval_10K"] = cross
    data["day"] = data["created_at"].dt.date
    following = data.groupby("day")["created_at"].shift(-1)
    data["delta_ms_day"] = (data["created_at"] - following).dt.total_seconds().mul(1000) * -1
    with np.errstate(divide="ignore", invalid="ignore"):
        for side in ("bid", "ask"):
            data[f"distance_{side}"] = data[f"{side}_agg"] / (data["interval_10K"] * data[f"{side}_spread"])
            data[f"distance_{side}_hat"] = data[f"{side}_agg"] / data[f"{side}_spread"]
    clean = ["bid_agg", "ask_agg", "bid_spread", "ask_spread", *DISTANCES]
    data[clean] = data[clean].replace([np.inf, -np.inf], np.nan)
    data["trading_date"] = data["created_at"].dt.normalize()
    return data


def safe_quantile(values: pd.Series, quantile: float) -> float:
    clean = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return float(clean.quantile(quantile)) if not clean.empty else np.nan


def classify_block(block: pd.DataFrame, thresholds: tuple[float, ...]) -> pd.Series:
    """Strict comparisons with priority W, then B, then A, then N."""
    bid_q2, ask_q2, bid_q25, ask_q25 = thresholds
    low_bid = block["distance_bid"].lt(bid_q2)
    low_ask = block["distance_ask"].lt(ask_q2)
    mode_b = low_bid & block["distance_ask_hat"].gt(ask_q25)
    mode_a = low_ask & block["distance_bid_hat"].gt(bid_q25)
    conditions = [mask.fillna(False).to_numpy(dtype=bool) for mask in (low_bid & low_ask, mode_b, mode_a)]
    return pd.Series(np.select(conditions, ["W", "B", "A"], default="N"), index=block.index)


def _initialize_stages(features: pd.DataFrame) -> pd.DataFrame:
    data = features.copy().sort_values("created_at", kind="stable").reset_index(drop=True)
    data["stage"], data["stage_ready"] = "N", False
    data["prediction_window_id"] = pd.Series(pd.NA, index=data.index, dtype="Int64")
    for column in DATE_COLUMNS:
        data[column] = pd.Series(pd.NaT, index=data.index, dtype="datetime64[ns]")
    for column in (*THRESHOLDS, "rolling_train_rows", "stage_B_ask_amountK", "stage_B_dynamic_ask_interval"):
        data[column] = np.nan
    return data


def _prediction_windows(data: pd.DataFrame, settings: BookStageSettings):
    dates = sorted(data["trading_date"].unique())
    for position in range(settings.history_days, len(dates)):
        date = pd.Timestamp(dates[position])
        last_time = data.loc[data["trading_date"].eq(date), "created_at"].max()
        start = pd.Timestamp.combine(date.date(), time.fromisoformat(settings.prediction_day_start))
        while start <= last_time:
            end = start + pd.Timedelta(hours=settings.prediction_hours)
            indices = data.index[data["trading_date"].eq(date) & data["created_at"].ge(start) & data["created_at"].lt(end)]
            if len(indices):
                train_start = pd.Timestamp.combine(pd.Timestamp(dates[position - settings.history_days]).date(), start.time())
                yield indices, train_start, start, end
            start = end


def _stage_b_diagnostics(data: pd.DataFrame) -> None:
    selected = data.loc[data["stage_ready"] & data["stage"].eq("B")]
    for _, block in selected.groupby("prediction_window_id", sort=True):
        median = block["bid_agg"].median()
        if pd.isna(median):
            continue
        amount_k = int(round(median))
        price = depth_weighted_price(block, "ask", amount_k * 1000)
        baseline = depth_weighted_price(block, "ask", 2000)
        data.loc[block.index, "stage_B_ask_amountK"] = amount_k
        data.loc[block.index, "stage_B_dynamic_ask_interval"] = _legacy_round((price / baseline - 1) * 100)


def classify_book_features(features: pd.DataFrame, settings: BookStageSettings | None = None, debug_sink: DebugSink | None = None) -> pd.DataFrame:
    """Classify legacy blocks or approved prior-only trading-time windows."""
    settings = settings or BookStageSettings()
    required = {"created_at", "trading_date", "bid_agg", *DISTANCES, *LEVEL_COLUMNS}
    missing = sorted(required - set(features.columns))
    if missing:
        raise ValueError(f"Stage classification input is missing columns: {missing}")
    _validate_identity(features)
    if not features["trading_date"].equals(features["created_at"].dt.normalize()):
        raise ValueError("trading_date must equal the normalized created_at date")
    if settings.history_mode == "rolling_trading":
        from production.rolling_stage import classify_rolling_stage
        return classify_rolling_stage(features, settings, debug_sink)
    data = _initialize_stages(features)
    for column in DISTANCES:
        values = pd.to_numeric(data[column], errors="raise").to_numpy(dtype=float, na_value=np.nan)
        data[column] = np.where(np.isfinite(values), values, np.nan)
    windows = []
    quantiles = (settings.distance_quantile,) * 2 + (settings.distance_hat_quantile,) * 2
    for window_id, (indices, train_start, start, end) in enumerate(_prediction_windows(data, settings), 1):
        train = data.loc[data["created_at"].ge(train_start) & data["created_at"].lt(start), list(DISTANCES)]
        thresholds = tuple(safe_quantile(train[column], q) for column, q in zip(DISTANCES, quantiles))
        ready = bool(np.isfinite(thresholds).all())
        for column, value in zip(DATE_COLUMNS, (start, end, train_start, start)):
            data.loc[indices, column] = value
        data.loc[indices, "prediction_window_id"] = window_id
        data.loc[indices, "rolling_train_rows"] = len(train)
        data.loc[indices, list(THRESHOLDS)] = thresholds
        if ready:
            data.loc[indices, "stage"] = classify_block(data.loc[indices], thresholds).to_numpy()
            data.loc[indices, "stage_ready"] = True
        windows.append({"prediction_window_id": window_id, "prediction_start": start, "prediction_end": end, "rolling_train_start": train_start, "rolling_train_end": start, "rolling_train_rows": len(train), "prediction_rows": len(indices), "thresholds_ready": ready, **dict(zip(THRESHOLDS, thresholds))})
    _stage_b_diagnostics(data)
    if debug_sink:
        window_columns = ["prediction_window_id", *DATE_COLUMNS, "rolling_train_rows", "prediction_rows", "thresholds_ready", *THRESHOLDS]
        debug_sink("rolling_thresholds", pd.DataFrame(windows, columns=window_columns))
        debug_sink("stage_classifications", data)
    data.attrs["book_stage"] = {"prediction_windows": len(windows), "stage_ready_rows": int(data["stage_ready"].sum()), "stage_counts": data["stage"].value_counts().to_dict(), "history_days": settings.history_days, "prediction_hours": settings.prediction_hours, "window_ids": "Local to this input history", "future_dependencies": ["delta_ms_day uses the next eligible Book", "Stage B amount uses the complete current block"]}
    return data


def calculate_book_stage(books: pd.DataFrame, settings: BookStageSettings | None = None, debug_sink: DebugSink | None = None) -> pd.DataFrame:
    """Return enriched eligible Books. Never reads or writes a file."""
    features = calculate_book_features(books, settings)
    if debug_sink:
        debug_sink("book_features", features)
    result = classify_book_features(features, settings, debug_sink)
    result.attrs["book_stage"].update(input_rows=len(books), output_rows=len(result), filtered_rows=len(books) - len(result))
    LOGGER.info("Book Stage calculation completed", extra=result.attrs["book_stage"])
    return result

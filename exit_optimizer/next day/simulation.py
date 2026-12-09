from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from itertools import product
from decimal import Decimal
from math import isfinite
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class Signal:
    id: int
    security: str
    timestamp: datetime
    model: int
    direction: int
    entry: float


@dataclass(frozen=True)
class Parameters:
    x: float
    y: float
    t: int
    w: float


class Calendar:
    def __init__(self, config):
        self.hours = config["hours"]
        self.overrides = {date.fromisoformat(day): hours for day, hours in config["overrides"].items()}
        if not self.hours or any(len(hours) != 2 or time.fromisoformat(hours[0]) >= time.fromisoformat(hours[1])
                                 for hours in [*self.hours.values(), *(h for h in self.overrides.values() if h)]):
            raise ValueError("Invalid session hours")

    def session(self, day):
        hours = self.overrides.get(day, self.hours.get(str(day.weekday())))
        if hours is None:
            return None
        return tuple(datetime.combine(day, time.fromisoformat(value)) for value in hours)

    def next_day(self, day):
        for offset in range(1, 367):
            candidate = day + timedelta(days=offset)
            if self.session(candidate):
                return candidate
        raise ValueError("Calendar has no next session")


def weighted_price(prices, quantities, cash):
    remaining = cash * 100
    filled = 0.
    for price, quantity in zip(prices, quantities, strict=True):
        if price > 0:
            size = min(quantity, remaining / price)
            filled += size
            remaining -= price * size
            if remaining <= 0.05:
                return (cash * 100 - remaining) / filled if filled else None
    return None


def book_air(values, cash):
    if any(value is None or not isfinite(value) or value < 0 for value in values):
        return None
    values = tuple(map(float, values))
    ask = weighted_price(values[:5], values[10:15], cash)
    bid = weighted_price(values[5:10], values[15:], cash)
    return ask - bid if ask is not None and bid is not None and ask >= bid > 0 else None


@dataclass
class Quotes:
    times: np.ndarray
    prices: np.ndarray
    air: np.ndarray

    def __post_init__(self):
        self.adjusted = self.prices + self.air[:, None] * np.array([0.5, -0.5])


class Position:
    def __init__(self, signal, calendar, books, complete_through):
        self.signal = signal
        day = signal.timestamp.date()
        self.session = calendar.session(day)
        next_day = calendar.next_day(day)
        self.next_session = calendar.session(next_day)
        self.same = books.get((signal.security, day))
        self.following = books.get((signal.security, next_day))
        self.next_complete = next_day <= complete_through
        # Cache indexes shared across combinations. Each cached value is an index or None.
        self.crossing = lru_cache(maxsize=None)(self._crossing)

    def eligible(self, minutes):
        if self.session is None:
            return False
        opening, close = self.session
        return opening <= self.signal.timestamp <= close - timedelta(minutes=minutes)

    def _crossing(self, next_day, begin, end, target, stop):
        quotes = self.following if next_day else self.same
        if quotes is None:
            return None
        low = np.searchsorted(quotes.times, np.datetime64(begin), side="left")
        high = (len(quotes.times) if end is None else
                np.searchsorted(quotes.times, np.datetime64(end), side="left"))
        s = self.signal
        index = 0 if s.direction == 2 else 1
        direction = 1 if s.direction == 2 else -1
        prices = quotes.adjusted if stop else quotes.prices
        returns = direction * (prices[low:high, index] / s.entry - 1)
        hit = returns < target / 100 - 1e-12 if stop else returns >= target / 100 - 1e-12
        return int(low + np.argmax(hit)) if np.any(hit) else None

    def outcome(self, params):
        for next_day, begin, quotes in (
            (False, self.signal.timestamp, self.same),
            (True, self.next_session[0], self.following),
        ):
            if quotes is None:
                return None
            deadline = begin + timedelta(minutes=params.t)
            stop = self.crossing(next_day, begin, None, params.y, True)
            profit = self.crossing(next_day, begin, deadline, params.x, False)
            timed = self.crossing(next_day, deadline, None, params.w, False)
            hits = [(index, priority, reason) for priority, (index, reason) in enumerate(
                ((stop, "Stop loss"), (profit, "Take profit"), (timed, "Timed exit"))) if index is not None]
            if hits:
                index, _, reason = min(hits)
                return self.result(quotes, index, reason, next_day)
            if next_day and self.next_complete:
                return self.result(quotes, len(quotes.times) - 1, "End of next session", True)
        return None

    def result(self, quotes, index, reason, next_day):
        long = self.signal.direction == 2
        side = 0 if long else 1
        prices = quotes.adjusted if reason == "Stop loss" else quotes.prices
        price = float(prices[index, side])
        return {
            "return_pct": (1 if long else -1) * (price / self.signal.entry - 1) * 100,
            "exit_time": str(quotes.times[index]),
            "exit_price": price,
            "exit_reason": reason,
            "carried": next_day,
            "stop_air": float(quotes.air[index]) if reason == "Stop loss" else None,
        }


def axis_values(spec, integer=False):
    low, high, step = (Decimal(str(spec[key])) for key in ("min", "max", "step"))
    if not all(value.is_finite() for value in (low, high, step)) or low > high or step <= 0:
        raise ValueError("Require finite min <= max and a positive step")
    if integer and any(value != value.to_integral_value() for value in (low, high, step)):
        raise ValueError("T range requires whole minutes")
    count = int((high - low) // step)
    if count > 100_000:
        raise ValueError("Too many points on one axis. Increase the step.")
    values = [low + index * step for index in range(count + 1)]
    if values[-1] != high:
        values.append(high)
    convert = int if integer else float
    return [convert(value) for value in values]


def grid(config, max_stop_to_take_profit=None):
    x, y, t, w = (axis_values(config[name], name == "t") for name in ("x", "y", "t", "w"))
    if min(x) <= 0 or max(y) >= 0 or min(t) <= 0:
        raise ValueError("X and T must be positive. Y must be a negative signed stop.")
    if max_stop_to_take_profit is None:
        return [Parameters(*values) for values in product(x, y, t, w)]
    limit = Decimal(str(max_stop_to_take_profit))
    if not limit.is_finite() or limit <= 0:
        raise ValueError("max_stop_to_take_profit must be positive and finite")
    pairs = [(target, stop) for target, stop in product(x, y)
             if abs(Decimal(str(stop))) <= limit * Decimal(str(target))]
    if not pairs:
        raise ValueError("No X and Y pair satisfies the stop-to-target cap")
    return [Parameters(target, stop, minutes, threshold)
            for (target, stop), minutes, threshold in product(pairs, t, w)]

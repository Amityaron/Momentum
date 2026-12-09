import os
from datetime import timedelta
from getpass import getpass
from contextlib import closing

import numpy as np
import pymysql

from simulation import Quotes, Signal, book_air

PREDICTIONS = """
SELECT prediction_id, TRIM(TRAILING '*' FROM security_key), prediction_time,
       no_2_minutes, p.signal, ask_price_1, bid_price_1
FROM momentum_predictions p
WHERE target_date >= %s AND target_date <= %s
  AND status = 'ACTIVE' AND p.signal IN (-2, 2) AND no_2_minutes IN (0, 1)
ORDER BY prediction_time, prediction_id
"""
DEPTH = ", ".join(f"{side}_{field}_{i}" for field in ("price", "quantity")
                  for side in ("ask", "bid") for i in range(1, 6))


def connect(settings):
    return pymysql.connect(
        host=os.environ.get("MOMENTUM_MYSQL_HOST", settings.get("host", "127.0.0.1")),
        port=int(os.environ.get("MOMENTUM_MYSQL_PORT", settings.get("port", 3306))),
        user=os.environ.get("MOMENTUM_MYSQL_USER", settings.get("user", "")),
        password=os.environ.get("MOMENTUM_MYSQL_PASSWORD") or getpass("MySQL password: "),
        database=os.environ.get("MOMENTUM_MYSQL_DATABASE", settings.get("database", "momentum_demo")),
        connect_timeout=10,
        read_timeout=90,
        charset="utf8mb4",
    )


def fetch_signals(cursor, start, end):
    cursor.execute(PREDICTIONS, (start, end))
    signals, invalid = [], 0
    for id_, security, stamp, model, direction, ask, bid in cursor.fetchall():
        if (ask is None or bid is None or not np.isfinite(float(ask)) or
                not np.isfinite(float(bid)) or not ask >= bid > 0):
            invalid += 1
            continue
        signals.append(Signal(id_, str(security), stamp, model, direction, float(ask if direction == 2 else bid)))
    return signals, invalid


def fetch_books(cursor, security, session, cash, start):
    lower, close = session
    lower = max(lower, start)
    end = close + timedelta(microseconds=1)
    times, prices, air = [], [], []
    while lower < end:
        upper = min(lower + timedelta(minutes=15), end)
        cursor.execute(f"""
            SELECT /*+ MAX_EXECUTION_TIME(25000) */ created_at, {DEPTH}
            FROM recorder_securities_log FORCE INDEX (idx_created_at)
            WHERE security_number IN (%s, %s) AND created_at >= %s AND created_at < %s
            ORDER BY created_at, id
        """, (security, str(int(security)), lower, upper))
        for stamp, *raw in cursor.fetchall():
            ask, bid = raw[0], raw[5]
            if (ask is None or bid is None or not np.isfinite(float(ask)) or
                    not np.isfinite(float(bid)) or not ask >= bid > 0):
                continue
            times.append(stamp)
            prices.append((float(bid), float(ask)))
            value = book_air(raw, cash)
            air.append(0.0 if value is None else value)
        lower = upper
    if not times:
        return None
    return Quotes(np.asarray(times, dtype="datetime64[us]"), np.asarray(prices), np.asarray(air))


def load(start, end, data_through, calendar, cash, settings, check=False):
    with closing(connect(settings)) as connection, connection.cursor() as cursor:
        cursor.execute("START TRANSACTION READ ONLY")
        signals, invalid = fetch_signals(cursor, start, end)
        if check:
            cursor.execute(f"SELECT created_at, {DEPTH} FROM recorder_securities_log LIMIT 0")
            return signals, {}, invalid
        windows = {}
        for signal in signals:
            day = signal.timestamp.date()
            if calendar.session(day) is None:
                continue
            key = signal.security, day
            windows[key] = min(signal.timestamp, windows.get(key, signal.timestamp))
            next_day = calendar.next_day(day)
            if next_day <= data_through:
                windows[signal.security, next_day] = calendar.session(next_day)[0]
        books = {}
        for (security, day), lower in sorted(windows.items(), key=lambda pair: (pair[0][1], pair[0][0])):
            print(f"Reading Books {day} {security}", flush=True)
            quotes = fetch_books(cursor, security, calendar.session(day), cash, lower)
            if quotes is not None:
                books[security, day] = quotes
    return signals, books, invalid


import argparse
import csv
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

from production.mysql_connection import connect_mysql, load_mysql_settings

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (0, 3, 5, 7, 10, 20, 30, 40, 60, 70, 100, 120)
OUTPUT = ROOT / "reports" / "prediction_book_quotes.csv"

QUERY = """
SELECT /*+ MAX_EXECUTION_TIME(60000) */
       p.prediction_id, p.security_key, p.target_date, p.event_id,
       p.event_revision, p.model_id, p.prediction_time, p.signal,
       p.probability_minus_2, p.probability_0, p.probability_2,
       p.feature_values_json, p.event_snapshot_json, p.feature_policy,
       p.status, p.no_2_minutes, p.ask_price_1, p.bid_price_1,
       p.outlier_ask_price_1, p.outlier_bid_price_1
FROM momentum_predictions AS p
WHERE p.ask_price_1 IS NOT NULL AND p.bid_price_1 IS NOT NULL
  AND p.outlier_ask_price_1 IS NOT NULL AND p.outlier_bid_price_1 IS NOT NULL
ORDER BY p.prediction_id
"""


BOOK_QUERY = """
SELECT /*+ MAX_EXECUTION_TIME(25000) */ created_at, ask_price_1, bid_price_1
FROM recorder_securities_log FORCE INDEX (idx_created_at)
WHERE security_number = %s AND created_at >= %s AND created_at < %s
ORDER BY created_at, id
LIMIT 1
"""


def match_quotes(cursor, predictions):
    quotes = {}
    cache = {}
    for row in predictions:
        key = str(row[1]).removesuffix("**")
        if not (key.isascii() and key.isdigit()):
            continue
        security, prediction = int(key), row[6]
        for horizon in HORIZONS:
            timestamp = prediction + timedelta(minutes=horizon)
            if timestamp.date() != prediction.date():
                continue
            identity = (security, timestamp)
            if identity not in cache:
                cursor.execute(BOOK_QUERY, (security, timestamp, prediction.date() + timedelta(days=1)))
                cache[identity] = cursor.fetchone()
            if cache[identity] is not None:
                quotes[row[0], horizon] = cache[identity]
    return quotes


INDEX_QUERY = """
SELECT /*+ MAX_EXECUTION_TIME(25000) */ IndexValue
FROM recorder_indexes_log
WHERE IndexCode = 52 AND IndexType = 1 AND created_at >= %s AND created_at < %s
ORDER BY created_at, id
LIMIT 1
"""

NAME_QUERY = """
SELECT /*+ MAX_EXECUTION_TIME(25000) */ security_name
FROM recorder_securites_fixed_data_log
WHERE security_number = %s AND security_name IS NOT NULL AND security_name <> ''
ORDER BY created_at DESC, id DESC
LIMIT 1
"""


def market_context(cursor, predictions):
    names, levels = {}, {}
    for row in predictions:
        security = str(row[1]).removesuffix("**")
        if security not in names and security.isascii() and security.isdigit():
            cursor.execute(NAME_QUERY, (int(security),))
            match = cursor.fetchone()
            names[security] = match[0] if match else None
        prediction = row[6]
        for horizon in HORIZONS:
            target = prediction + timedelta(minutes=horizon)
            bound = prediction.date() + timedelta(days=1)
            key = (target, bound)
            if key in levels or target.date() != prediction.date():
                continue
            cursor.execute(INDEX_QUERY, (target, bound))
            match = cursor.fetchone()
            levels[key] = match[0] if match else None
    return names, levels

def main():
    parser = argparse.ArgumentParser(description="Export predictions with the first Book quote at or after prediction time")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--market-context", action="store_true", help="Include security names and TA-35 levels")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    settings = load_mysql_settings(ROOT / "config" / "mysql.yaml")
    temporary = None
    rows = matched = 0
    try:
        with closing(connect_mysql(settings)) as connection, connection.cursor() as cursor:
            cursor.execute("START TRANSACTION READ ONLY")
            cursor.execute(QUERY)
            header = [field[0] for field in cursor.description]
            predictions = cursor.fetchall()
            quotes = match_quotes(cursor, predictions)
            names, levels = market_context(cursor, predictions) if args.market_context else ({}, {})
            with NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="",
                                    dir=args.output.parent, delete=False) as handle:
                temporary = Path(handle.name)
                writer = csv.writer(handle)
                writer.writerow([*header, "book_created_at", "book_ask_price_1", "book_bid_price_1",
                                 *(f"book_{minute}m_{side}_price_1"
                                   for minute in HORIZONS[1:] for side in ("ask", "bid")),
                                 *(["security_name", *(f"ta35_{m}m" for m in HORIZONS)] if args.market_context else [])])
                for row in predictions:
                    base = quotes.get((row[0], 0), (None, None, None))
                    exits = [price for minute in HORIZONS[1:]
                             for price in quotes.get((row[0], minute), (None, None, None))[1:]]
                    context = []
                    if args.market_context:
                        prediction = row[6]
                        bound = prediction.date() + timedelta(days=1)
                        context = [names.get(str(row[1]).removesuffix("**")),
                                   *(levels.get((prediction + timedelta(minutes=m), bound)) for m in HORIZONS)]
                    writer.writerow([*row, *base, *exits, *context])
            rows, matched = len(predictions), sum((row[0], 0) in quotes for row in predictions)
        temporary.replace(args.output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"{args.output}: {rows} predictions, {matched} matched Book records")


if __name__ == "__main__":
    main()


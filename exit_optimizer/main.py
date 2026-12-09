import argparse
import csv
import json
from collections import defaultdict
from dataclasses import asdict
from datetime import date, datetime, timedelta
from math import ceil
from zoneinfo import ZoneInfo
from pathlib import Path
from statistics import mean, stdev

from simulation import Calendar, Position, grid


def statistics(pairs):
    returns = [result["return_pct"] for _, result in pairs if result is not None]
    return {
        "opened": len(pairs),
        "closed": len(returns),
        "unresolved": len(pairs) - len(returns),
        "profitable": sum(value > 0 for value in returns),
        "mean_return_pct": mean(returns) if returns else None,
        "std_return_pct": stdev(returns) if len(returns) > 1 else None,
    }


def evaluate(positions, params):
    return [(p, p.outcome(params)) for p in positions if p.eligible(params.t)]


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def optimize(config, positions, combinations, holdout):
    records, per_security, trades, summaries = [], [], [], {}
    for model in (0, 1):
        own = [p for p in positions if p.signal.model == model]
        train = [p for p in own if p.signal.timestamp.date() < holdout]
        test = [p for p in own if p.signal.timestamp.date() >= holdout]
        candidates = []
        for params in combinations:
            stats = statistics(evaluate(train, params))
            row = {"model": model, **asdict(params), "skipped_by_session": len(train) - stats["opened"], **stats}
            records.append(row)
            if (stats["closed"] >= config["min_train_closed"] and
                    stats["closed"] / stats["opened"] >= config["min_train_coverage"]):
                candidates.append((params, row))
        if not candidates:
            summaries[model] = {"status": "INSUFFICIENT_TRAINING_TRADES", "train_signals": len(train)}
            continue
        best, winner = max(candidates, key=lambda item: (item[1]["mean_return_pct"], item[1]["closed"]))
        near = [asdict(params) for params, row in candidates if
                winner["mean_return_pct"] - row["mean_return_pct"] <= config["near_best_pp"]]
        summary = {"best": asdict(best), "near_best_count": len(near),
                   "near_best_ranges": {key: [min(row[key] for row in near), max(row[key] for row in near)]
                                        for key in near[0]}}
        summaries[model] = summary
        for split, pool in (("train", train), ("holdout", test)):
            pairs = evaluate(pool, best)
            summary[split] = {"signals": len(pool), **statistics(pairs)}
            groups = defaultdict(list)
            for position, result in pairs:
                s = position.signal
                groups[s.security].append((position, result))
                detail = result or dict(exit_time=None, exit_price=None, exit_reason="Unresolved",
                                        return_pct=None, carried=None, stop_air=None)
                trades.append({"model": model, "split": split, "security": s.security,
                               "prediction_id": s.id, "entry_time": s.timestamp,
                               "entry_price": s.entry, "side": "Long" if s.direction == 2 else "Short",
                               **{key: detail[key] for key in ("exit_time", "exit_price", "exit_reason",
                                                              "return_pct", "carried", "stop_air")}})
            for security in sorted({p.signal.security for p in pool}):
                per_security.append({"model": model, "split": split, "security": security,
                                     **statistics(groups[security])})
    return summaries, records, per_security, trades


def main():
    parser = argparse.ArgumentParser(description="Standalone same-day exit rules grid search")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results_same_day"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-config", action="store_true")
    mode.add_argument("--check-sql", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    yesterday = datetime.now(ZoneInfo("Asia/Jerusalem")).date() - timedelta(days=1)
    first, split_date, last, last_book = (
        date.fromisoformat(config[key]) if config.get(key) else None
        for key in ("start_date", "holdout_start", "end_date", "book_through")
    )
    start, end, complete = first or date(1000, 1, 1), last or last_book or yesterday, last_book or yesterday
    if not start <= end <= complete or (split_date and not start < split_date <= end):
        parser.error("Require start_date <= end_date <= book_through and a holdout inside the sample")
    fraction = config["holdout_fraction"]
    if not 0 < fraction < 1:
        parser.error("holdout_fraction must be between 0 and 1")
    if (config["air_cash"] <= 0 or config["min_train_closed"] < 1 or
            not 0 < config["min_train_coverage"] <= 1 or config["near_best_pp"] < 0):
        parser.error("Invalid Air, coverage or sensitivity settings")
    calendar = Calendar(config["calendar"])
    combinations = grid(config["grid"], config["max_stop_to_take_profit"])
    print(f"{len(combinations)} grid combinations per model", flush=True)
    if args.validate_config:
        return
    from mysql_data import load
    signals, books, invalid = load(start, end, calendar, config["air_cash"], config.get("mysql", {}), check=args.check_sql)
    print(f"Valid signals: {len(signals)}. Invalid entry quotes: {invalid}.", flush=True)
    days = sorted({signal.timestamp.date() for signal in signals
                   if calendar.session(signal.timestamp.date()) is not None})
    if len(days) < 3:
        parser.error("At least three signal dates are required for chronological validation")
    holdout = split_date or days[max(2, len(days) - ceil(len(days) * fraction))]
    print(f"Signal dates: {days[0]} to {days[-1]} across {len(days)} days. "
          f"Holdout starts {holdout}. Books through {complete}.", flush=True)
    if args.check_sql:
        return
    positions = [Position(s, calendar, books) for s in signals]
    summary, records, per_security, trades = optimize(config, positions, combinations, holdout)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "grid.csv", records)
    write_csv(args.output / "by_security.csv", per_security)
    write_csv(args.output / "positions.csv", trades)
    (args.output / "summary.json").write_text(json.dumps(
        {"invalid_entries": invalid, "resolved_sample": {
             "first_signal_date": str(days[0]), "last_signal_date": str(days[-1]),
             "signal_days": len(days), "holdout_start": str(holdout), "book_through": str(complete)},
         "config": config, "exit_policy": "same_day", "models": summary}, indent=2), encoding="utf-8")
    print(f"Results: {args.output.resolve()}")


if __name__ == "__main__":
    main()


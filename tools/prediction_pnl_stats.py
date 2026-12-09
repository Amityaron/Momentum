import argparse
import csv
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


from tools.export_prediction_book_quotes import HORIZONS as EXPORT_HORIZONS

HORIZONS = EXPORT_HORIZONS[1:]


def pnl(row, horizon):
    if row["signal"] == "2":
        entry, exit_ = row["ask_price_1"], row[f"book_{horizon}m_bid_price_1"]
        direction = 1
    else:
        entry, exit_ = row["bid_price_1"], row[f"book_{horizon}m_ask_price_1"]
        direction = -1
    try:
        entry, exit_ = Decimal(entry), Decimal(exit_)
    except InvalidOperation:
        return None
    if not entry.is_finite() or not exit_.is_finite() or entry <= 0 or exit_ <= 0:
        return None
    profit = direction * (exit_ - entry)
    return profit, 100 * profit / entry


def main():
    parser = argparse.ArgumentParser(description="Summarize gross P&L by security and no_2_minutes")
    parser.add_argument("input", nargs="?", type=Path,
                        default=ROOT / "reports" / "prediction_book_quotes.csv")
    args = parser.parse_args()
    groups = defaultdict(list)
    missing = defaultdict(int)
    profiles = set()
    with args.input.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"security_key", "signal", "no_2_minutes", "ask_price_1", "bid_price_1",
                    *(f"book_{minute}m_{side}_price_1" for minute in HORIZONS for side in ("ask", "bid"))}
        if absent := required - set(reader.fieldnames or ()):
            parser.error(f"Missing columns: {', '.join(sorted(absent))}")
        for row in reader:
            security, flag = row["security_key"], row["no_2_minutes"]
            if not security or flag not in {"0", "1"}:
                continue
            profiles.add((security, flag))
            if row["signal"] not in {"-2", "2"}:
                continue
            for horizon in HORIZONS:
                key = (security, flag, horizon)
                result = pnl(row, horizon)
                if result is None:
                    missing[key] += 1
                else:
                    groups[key].append(result)
    for security, flag in sorted(profiles):
        print(f"\nsecurity_key={security} no_2_minutes={flag}")
        for horizon in HORIZONS:
            key = (security, flag, horizon)
            trades = groups[key]
            line = (f"  horizon_minutes={horizon:3} trades={len(trades):3} "
                    f"missing_or_invalid_price={missing[key]}")
            if trades:
                line += (f"  mean_gross_pnl={mean(p for p, _ in trades):.6f}"
                         f"  mean_return_pct={mean(r for _, r in trades):.6f}"
                         f"  win_rate_pct={100 * sum(p > 0 for p, _ in trades) / len(trades):.2f}")
            print(line)



if __name__ == "__main__":
    main()


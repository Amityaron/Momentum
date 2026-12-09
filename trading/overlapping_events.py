"""Consolidate overlapping live Outliers under the first saved event identity."""
import pandas as pd

from production.database.state_events import OUTLIER_QUOTE_NAMES, is_live_identity

RANGES = ("price", "qty_sum", "diff", "vwap_slope", "z_score")
LOWER = ["event_start", "event_confirm_time", "diff1", "vwap_slope1", "z_score_L",
         *(f"{name}_min" for name in (*RANGES, "deal_count"))]
UPPER = ["event_end", "event_distance_minutes", "rows_in_event_area",
         "diff99", "vwap_slope99", "z_score_H",
         *(f"{name}_max" for name in (*RANGES, "deal_count")),
         *(f"Stage_time_{letter}" for letter in "ABW")]


def combine_events(saved, incoming):
    merged = dict(saved, event_status="CONFIRMED")
    flags = {name for name in incoming if name.endswith("_or") or name.startswith("dummy_")}
    for columns, operation in ((LOWER, min), ([*UPPER, *flags], max)):
        for name in columns:
            values = [row[name] for row in (saved, incoming)
                      if name in row and pd.notna(row[name])]
            if values:
                merged[name] = operation(values)
    for name in ("event_relation", "move_outlier_reason_first"):
        parts = [token for row in (saved, incoming)
                 if pd.notna(row.get(name)) for token in str(row[name]).split(",") if token]
        if parts:
            merged[name] = ",".join(dict.fromkeys(parts))
    for name in RANGES:
        low, high = merged.get(f"{name}_min"), merged.get(f"{name}_max")
        if pd.notna(low) and pd.notna(high):
            merged[f"{name}_range"] = high - low
    if merged.get("rows_in_event_area"):
        seconds = merged["rows_in_event_area"] * 60
        merged["event_area_max_seconds"] = seconds
        for letter in "ABW":
            merged[f"Stage_time_{letter}_share_of_event"] = (merged.get(f"Stage_time_{letter}") or 0) / seconds
    merged["Stage_dummy_count"] = sum(int(merged.get(f"dummy_{letter}") or 0) for letter in "ABW")
    merged["Stage_has_any_dummy"] = int(merged["Stage_dummy_count"] > 0)
    return merged


def book_quote(books, confirmed_at):
    if "book_created_at" not in books:
        return {}
    confirmed_at = pd.Timestamp(confirmed_at)
    eligible = books.loc[books["book_created_at"].between(confirmed_at.normalize(), confirmed_at)]
    if eligible.empty:
        return {}
    latest = eligible.loc[eligible["book_created_at"].eq(eligible["book_created_at"].max())]
    row = latest.loc[pd.to_numeric(latest["source_id_key"]).idxmax()]
    return {"bid_price1": row["bid_price_1"], "ask_price1": row["ask_price_1"]}


def merge_saved_event(repository, event, books):
    table = repository.config.table("outliers")
    day = pd.Timestamp(event["target_date"]).date()
    with repository.connection.cursor() as cursor:
        cursor.execute(
            f"SELECT * FROM {table} WHERE security_key=%s AND target_date=%s "
            "AND event_start <= %s AND event_end >= %s "
            "ORDER BY event_confirm_time, event_id FOR UPDATE",
            (repository.config.security, day, pd.Timestamp(event["event_end"]).to_pydatetime(),
             pd.Timestamp(event["event_start"]).to_pydatetime()),
        )
        columns = [field[0] for field in cursor.description]
        rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
    canonical = next((row for row in rows if is_live_identity(row)), None)
    merged = combine_events(canonical, event) if canonical else dict(event)
    if canonical:
        for logical, aliases in OUTLIER_QUOTE_NAMES.items():
            merged[logical] = next((canonical[name] for name in aliases
                                    if pd.notna(canonical.get(name))), None)
    # Keep the original quote if its confirmation is unchanged and its Book is outside the cache.
    if canonical is None or pd.Timestamp(merged["event_confirm_time"]) < pd.Timestamp(canonical["event_confirm_time"]):
        merged.update(bid_price1=None, ask_price1=None)
        merged.update(book_quote(books, merged["event_confirm_time"]))
    elif any(pd.isna(merged.get(name)) for name in ("bid_price1", "ask_price1")):
        merged.update(book_quote(books, merged["event_confirm_time"]))
    return merged

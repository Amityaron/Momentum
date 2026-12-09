# ============================================================
# MERGED PIPELINE: CREATE FULL Y DATASET
#
# 1) load deals
# 2) filter trading hours by date-specific rules
# 3) aggregate to 1-minute data
# 4) build f1/f2 marker points
# 5) run Mann-Kendall trend-window search
# 6) select best windows
# 7) fill gaps with "no significant trend"
# 8) create Y labels
# 9) concatenate all days into one dataframe: minute_full_with_y
# ============================================================

import pandas as pd
import numpy as np
from scipy.stats import kendalltau


# ============================================================
# PARAMETERS - CHANGE ONLY HERE
# ============================================================
deal_path = r"data/input/deal00767012.csv"

# Optional book-stage CSV.
# This file should include at least:
#   created_at, total_volume, stage
# Recommended also:
#   security_number, stage_ready
stage_book_path = r"data/input/df_Stage_Book767012.csv"

# If True, the pipeline adds a new minute-level column named `stage`.
# The value is an ordered string sequence such as "NNWBA".
# In Python you can convert it back to a list with: list(stage_string).
USE_STAGE_BOOK = True

# Matching logic:
#   deal[DEAL_TURNOVER_COL] == df_stage_book[STAGE_BOOK_TOTAL_VOLUME_COL]
# optionally also same trading day and same security.
DEAL_TURNOVER_COL = "turnover"
DEAL_SECURITY_COL = "security"
STAGE_BOOK_TIME_COL = "created_at"
STAGE_BOOK_TOTAL_VOLUME_COL = "total_volume"
STAGE_BOOK_STAGE_COL = "stage"
STAGE_BOOK_SECURITY_COL = "security_number"
STAGE_BOOK_READY_COL = "stage_ready"

# If True, match also by deal[security] == df_stage_book[security_number].
# If your deal security column is not the same ID as security_number, set this to False.
MATCH_STAGE_BY_SECURITY = False

# If True and `stage_ready` exists, keep only rows where stage_ready is True/1.
FILTER_ONLY_STAGE_READY = False

# You said you do not care about looking forward, so for the last matched deal
# in a minute the context window is [book_time, book_time + half_gap].
# Set False if you want strict no-forward-leakage behavior.
STAGE_LOOK_FORWARD_FOR_LAST_DEAL = True

# Keep only these stage letters. Anything else is dropped.
VALID_STAGE_VALUES = {"N", "B", "A", "W"}


PROCESS_START_DATE = "2025-03-26"
PROCESS_END_DATE = "2026-03-26"
PROCESS_WEEKS = 1

min_periods = 25
max_periods = 100
alpha = 0.05

# Additional Mann-Kendall trend-quality filters
# A trend must be statistically significant, directional, strong enough,
# and large enough in VWAP percentage change.
min_abs_tau = 0.35          # use 0.30 if you want more signals, 0.35 is stricter
min_abs_change_pct = 0.3   # minimum VWAP move in percent, e.g. 0.3 means 0.3%

# ============================================================
# TWO-STAGE TREND END ADJUSTMENT
#
# Stage 1:
#   Mann-Kendall finds statistically significant trend windows.
#
# Stage 2:
#   For each selected trend window:
#       increasing -> move window_end to local max inside the MK window
#       decreasing -> move window_end to local min inside the MK window
#
# This changes the actual Y labels because create_y_for_day will use
# the adjusted window_start/window_end.
# ============================================================

ADJUST_TREND_END_TO_EXTREME = True

# Use "vwap_1m" because Mann-Kendall is calculated on VWAP.
# You can change to "price_1m" if you want labels to end at price extremes.
TREND_END_ADJUST_PRICE_COL = "vwap_1m"

# If the adjusted window becomes too short, keep the original MK window.
# Example: if the local peak is too close to the start.
MIN_ADJUSTED_WINDOW_POINTS = 15
KEEP_ORIGINAL_WINDOW_IF_ADJUSTED_TOO_SHORT = True

top_n_best_windows = 10

FILL_UNCLASSIFIED_Y_WITH_ZERO = True


# ============================================================
# TRADING SESSION RULES
#
# Rule 1:
#   2025-03-26 until 2026-01-01
#   Sunday to Thursday
#   10:20 until 17:00
#
# Rule 2:
#   From 2026-01-01 until 2026-03-26
#   Monday to Thursday
#   10:20 until 17:00
#
# Rule 3:
#   From 2026-01-01 until 2026-03-26
#   Friday
#   10:20 until 13:30
# ============================================================

RULE_CHANGE_DATE = pd.Timestamp("2026-01-01")

SESSION_START_BEFORE = "10:20"
SESSION_END_BEFORE = "17:00"

SESSION_START_MON_THU_AFTER = "10:20"
SESSION_END_MON_THU_AFTER = "17:00"

SESSION_START_FRI_AFTER = "10:20"
SESSION_END_FRI_AFTER = "13:30"


# ============================================================
# TRADING-HOURS FILTER
# ============================================================

def filter_trading_hours(df):
    df = df.copy()

    df["target_date"] = df["created_at"].dt.normalize()

    weekday = df["created_at"].dt.weekday
    time_value = df["created_at"].dt.time

    # pandas weekday:
    # Monday    = 0
    # Tuesday   = 1
    # Wednesday = 2
    # Thursday  = 3
    # Friday    = 4
    # Saturday  = 5
    # Sunday    = 6

    before_change = df["target_date"] < RULE_CHANGE_DATE
    after_change = df["target_date"] >= RULE_CHANGE_DATE

    # ========================================================
    # Before 2026-01-01:
    # Sunday to Thursday, 10:20-17:00
    # ========================================================

    before_sun_thu_mask = (
        before_change
        & weekday.isin([6, 0, 1, 2, 3])
        & (time_value >= pd.to_datetime(SESSION_START_BEFORE).time())
        & (time_value <= pd.to_datetime(SESSION_END_BEFORE).time())
    )

    # ========================================================
    # From 2026-01-01:
    # Monday to Thursday, 10:20-17:00
    # ========================================================

    after_mon_thu_mask = (
        after_change
        & weekday.isin([0, 1, 2, 3])
        & (time_value >= pd.to_datetime(SESSION_START_MON_THU_AFTER).time())
        & (time_value <= pd.to_datetime(SESSION_END_MON_THU_AFTER).time())
    )

    # ========================================================
    # From 2026-01-01:
    # Friday, 10:20-13:30
    # ========================================================

    after_fri_mask = (
        after_change
        & (weekday == 4)
        & (time_value >= pd.to_datetime(SESSION_START_FRI_AFTER).time())
        & (time_value <= pd.to_datetime(SESSION_END_FRI_AFTER).time())
    )

    filtered = df[
        before_sun_thu_mask
        | after_mon_thu_mask
        | after_fri_mask
    ].copy()


    return filtered


# ============================================================
# BOOK-STAGE HELPERS
# ============================================================

def _normalize_int_like_key(s: pd.Series) -> pd.Series:
    """
    Normalize volume/security keys so 42669, 42669.0 and "42669"
    become the same key: "42669".
    """
    raw = s.astype(str).str.strip()
    numeric = pd.to_numeric(s, errors="coerce")

    out = raw.copy()
    mask = numeric.notna()
    out.loc[mask] = numeric.loc[mask].round(0).astype("Int64").astype(str)

    out = out.replace({"<NA>": pd.NA, "nan": pd.NA, "None": pd.NA, "": pd.NA})
    return out


def load_and_prepare_stage_book(stage_book_path, start_date=None, end_date=None):
    """
    Load df_Stage_Book.csv and prepare the columns needed for matching:
        created_at, total_volume, stage, optional security_number.
    """
    if stage_book_path is None or not USE_STAGE_BOOK:
        return None

    stage_book_path = str(stage_book_path)
    stage_book = pd.read_csv(stage_book_path)

    required_cols = [
        STAGE_BOOK_TIME_COL,
        STAGE_BOOK_TOTAL_VOLUME_COL,
        STAGE_BOOK_STAGE_COL,
    ]
    missing = [c for c in required_cols if c not in stage_book.columns]
    if missing:
        raise ValueError(f"Stage book file is missing required columns: {missing}")

    stage_book = stage_book.copy()
    stage_book[STAGE_BOOK_TIME_COL] = pd.to_datetime(
        stage_book[STAGE_BOOK_TIME_COL],
        errors="coerce",
    )
    stage_book[STAGE_BOOK_TOTAL_VOLUME_COL] = pd.to_numeric(
        stage_book[STAGE_BOOK_TOTAL_VOLUME_COL],
        errors="coerce",
    )
    stage_book[STAGE_BOOK_STAGE_COL] = (
        stage_book[STAGE_BOOK_STAGE_COL]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    stage_book = stage_book.dropna(
        subset=[
            STAGE_BOOK_TIME_COL,
            STAGE_BOOK_TOTAL_VOLUME_COL,
            STAGE_BOOK_STAGE_COL,
        ]
    ).copy()

    stage_book = stage_book[
        stage_book[STAGE_BOOK_STAGE_COL].isin(VALID_STAGE_VALUES)
    ].copy()

    if FILTER_ONLY_STAGE_READY and STAGE_BOOK_READY_COL in stage_book.columns:
        ready_numeric = pd.to_numeric(stage_book[STAGE_BOOK_READY_COL], errors="coerce")
        ready_bool = (
            ready_numeric.eq(1)
            | stage_book[STAGE_BOOK_READY_COL].astype(str).str.lower().isin(["true", "yes"])
        )
        stage_book = stage_book[ready_bool].copy()

    # Optional date-range filter. Add one day buffer because the stage context can look around edge times.
    if start_date is not None:
        start_ts = pd.Timestamp(start_date).normalize() - pd.Timedelta(days=1)
        stage_book = stage_book[stage_book[STAGE_BOOK_TIME_COL].dt.normalize() >= start_ts].copy()

    if end_date is not None:
        end_ts = pd.Timestamp(end_date).normalize() + pd.Timedelta(days=1)
        stage_book = stage_book[stage_book[STAGE_BOOK_TIME_COL].dt.normalize() <= end_ts].copy()

    stage_book["target_date"] = stage_book[STAGE_BOOK_TIME_COL].dt.normalize()
    stage_book["_stage_time"] = stage_book[STAGE_BOOK_TIME_COL]
    stage_book["_stage"] = stage_book[STAGE_BOOK_STAGE_COL]
    stage_book["_stage_volume_key"] = _normalize_int_like_key(stage_book[STAGE_BOOK_TOTAL_VOLUME_COL])

    if MATCH_STAGE_BY_SECURITY and STAGE_BOOK_SECURITY_COL in stage_book.columns:
        stage_book["_stage_security_key"] = _normalize_int_like_key(stage_book[STAGE_BOOK_SECURITY_COL])
    else:
        stage_book["_stage_security_key"] = "ALL"

    # Stable row id for duplicate removal after context + matched rows are joined.
    stage_book = stage_book.sort_values(["target_date", "_stage_time"]).reset_index(drop=True)
    stage_book["_stage_row_id"] = np.arange(len(stage_book))

    print("Stage book loaded:", stage_book_path)
    print("Stage book rows after cleaning:", len(stage_book))
    print("Stage book date range:", stage_book["_stage_time"].min(), "until", stage_book["_stage_time"].max())
    print("Stage value counts:")
    print(stage_book["_stage"].value_counts(dropna=False).sort_index())

    return stage_book


def _make_match_key(target_date, volume_key, security_key):
    if MATCH_STAGE_BY_SECURITY:
        return (pd.Timestamp(target_date).normalize(), security_key, volume_key)
    return (pd.Timestamp(target_date).normalize(), volume_key)


def _make_day_context_key(target_date, security_key):
    if MATCH_STAGE_BY_SECURITY:
        return (pd.Timestamp(target_date).normalize(), security_key)
    return pd.Timestamp(target_date).normalize()


def build_stage_lookups(stage_book: pd.DataFrame):
    """
    Build dictionaries used for fast lookup during minute aggregation.
    """
    if stage_book is None or stage_book.empty:
        return {}, {}

    if MATCH_STAGE_BY_SECURITY:
        match_group_cols = ["target_date", "_stage_security_key", "_stage_volume_key"]
        context_group_cols = ["target_date", "_stage_security_key"]
    else:
        match_group_cols = ["target_date", "_stage_volume_key"]
        context_group_cols = ["target_date"]

    match_lookup = {}
    for key, g in stage_book.groupby(match_group_cols, sort=False):
        match_lookup[key] = g.sort_values("_stage_time").copy()

    day_context_lookup = {}
    for key, g in stage_book.groupby(context_group_cols, sort=False):
        day_context_lookup[key] = g.sort_values("_stage_time").copy()

    return match_lookup, day_context_lookup


def _empty_stage_minute_features():
    """
    Default values for one minute when no matching stage rows exist.
    Stage_time_* values are in seconds.
    """
    return {
        "stage": "",
        "Stage_time_A": 0.0,
        "Stage_time_B": 0.0,
        "Stage_time_W": 0.0,
        "dummy_A": 0,
        "dummy_B": 0,
        "dummy_W": 0,
    }


def calculate_stage_time_seconds_for_minute(all_stage_rows, minute_start, minute_end):
    """
    Calculate how many seconds inside one 1-minute bar were spent in A/B/W stages.

    Logic:
      - Each book row starts at its _stage_time.
      - It lasts until the next selected book row's _stage_time.
      - The last selected book row lasts until minute_end.
      - Every interval is clipped to [minute_start, minute_end].

    Therefore:
      Stage_time_A + Stage_time_B + Stage_time_W <= 60 seconds.

    Notes:
      - N is intentionally ignored.
      - If several book rows have the exact same timestamp, earlier rows at that
        timestamp receive zero duration. This avoids double-counting time.
    """
    out = {
        "Stage_time_A": 0.0,
        "Stage_time_B": 0.0,
        "Stage_time_W": 0.0,
    }

    if all_stage_rows is None or all_stage_rows.empty:
        return out

    minute_start = pd.Timestamp(minute_start)
    minute_end = pd.Timestamp(minute_end)

    rows = all_stage_rows.copy()
    rows = rows.dropna(subset=["_stage_time", "_stage"]).copy()

    if rows.empty:
        return out

    rows["_stage_time"] = pd.to_datetime(rows["_stage_time"], errors="coerce")
    rows = rows.dropna(subset=["_stage_time"]).copy()

    if rows.empty:
        return out

    rows = rows.sort_values(["_stage_time", "_stage_row_id"]).reset_index(drop=True)

    # Next selected book timestamp. For the last selected row, clip at minute_end.
    rows["_next_stage_time"] = rows["_stage_time"].shift(-1)
    rows["_next_stage_time"] = rows["_next_stage_time"].fillna(minute_end)

    for _, row in rows.iterrows():
        stage_value = str(row["_stage"]).upper().strip()

        if stage_value not in ["A", "B", "W"]:
            continue

        start_time = max(pd.Timestamp(row["_stage_time"]), minute_start)
        end_time = min(pd.Timestamp(row["_next_stage_time"]), minute_end)

        duration_sec = (end_time - start_time).total_seconds()

        if duration_sec <= 0:
            continue

        out[f"Stage_time_{stage_value}"] += duration_sec

    # Floating-point safety: never allow total extreme time above 60 seconds.
    total_extreme = out["Stage_time_A"] + out["Stage_time_B"] + out["Stage_time_W"]
    max_seconds = (minute_end - minute_start).total_seconds()

    if total_extreme > max_seconds and total_extreme > 0:
        scale = max_seconds / total_extreme
        out["Stage_time_A"] *= scale
        out["Stage_time_B"] *= scale
        out["Stage_time_W"] *= scale

    out["Stage_time_A"] = round(float(out["Stage_time_A"]), 6)
    out["Stage_time_B"] = round(float(out["Stage_time_B"]), 6)
    out["Stage_time_W"] = round(float(out["Stage_time_W"]), 6)

    return out


def build_stage_sequence_for_minute(deal_minute_df, match_lookup, day_context_lookup):
    """
    Build one ordered stage string and stage-duration features for one minute.

    For each deal in the minute:
      1. Match deal turnover to stage book total_volume.
      2. Add all matching stage rows.
      3. Add context around the first matched deal and the last matched deal.

    Returned value is a dictionary:
        {
            "stage": "NNWBA",
            "Stage_time_A": seconds in A inside this 1-minute bar,
            "Stage_time_B": seconds in B inside this 1-minute bar,
            "Stage_time_W": seconds in W inside this 1-minute bar,
            "dummy_A": 1 if A exists in stage else 0,
            "dummy_B": 1 if B exists in stage else 0,
            "dummy_W": 1 if W exists in stage else 0,
        }
    """
    if deal_minute_df.empty:
        return _empty_stage_minute_features()

    g = deal_minute_df.copy().sort_values("created_at")

    minute_start = pd.Timestamp(g["created_at"].min()).floor("min")
    minute_end = minute_start + pd.Timedelta(minutes=1)

    first_deal_time = g["created_at"].min()
    last_deal_time = g["created_at"].max()
    time_gap = last_deal_time - first_deal_time

    if pd.isna(time_gap) or time_gap < pd.Timedelta(0):
        time_gap = pd.Timedelta(0)

    half_gap = time_gap / 2

    collected_parts = []
    first_match_info = None
    last_match_info = None

    for _, deal_row in g.iterrows():
        target_date = pd.Timestamp(deal_row["target_date"]).normalize()
        volume_key = deal_row.get("_deal_volume_key", pd.NA)

        if pd.isna(volume_key):
            continue

        if MATCH_STAGE_BY_SECURITY:
            security_key = deal_row.get("_deal_security_key", pd.NA)
            if pd.isna(security_key):
                continue
        else:
            security_key = "ALL"

        match_key = _make_match_key(target_date, volume_key, security_key)
        matched_books = match_lookup.get(match_key)

        if matched_books is None or matched_books.empty:
            continue

        matched_books = matched_books.sort_values("_stage_time")
        collected_parts.append(matched_books)

        current_match_info = {
            "target_date": target_date,
            "security_key": security_key,
            "first_book_time": matched_books["_stage_time"].min(),
            "last_book_time": matched_books["_stage_time"].max(),
        }

        if first_match_info is None:
            first_match_info = current_match_info
        last_match_info = current_match_info

    if not collected_parts:
        return _empty_stage_minute_features()

    # Context around first matched deal: backward only.
    if first_match_info is not None:
        context_key = _make_day_context_key(
            first_match_info["target_date"],
            first_match_info["security_key"],
        )
        day_books = day_context_lookup.get(context_key)
        if day_books is not None and not day_books.empty:
            end_time = first_match_info["first_book_time"]
            start_time = end_time - half_gap
            first_context = day_books[
                (day_books["_stage_time"] >= start_time)
                & (day_books["_stage_time"] <= end_time)
            ].copy()
            if not first_context.empty:
                collected_parts.append(first_context)

    # Context around last matched deal.
    # Because STAGE_LOOK_FORWARD_FOR_LAST_DEAL=True, this can look forward.
    # Set it to False above if you want only backward context.
    if last_match_info is not None:
        context_key = _make_day_context_key(
            last_match_info["target_date"],
            last_match_info["security_key"],
        )
        day_books = day_context_lookup.get(context_key)
        if day_books is not None and not day_books.empty:
            if STAGE_LOOK_FORWARD_FOR_LAST_DEAL:
                start_time = last_match_info["last_book_time"]
                end_time = start_time + half_gap
            else:
                end_time = last_match_info["last_book_time"]
                start_time = end_time - half_gap

            last_context = day_books[
                (day_books["_stage_time"] >= start_time)
                & (day_books["_stage_time"] <= end_time)
            ].copy()
            if not last_context.empty:
                collected_parts.append(last_context)

    all_stage_rows = pd.concat(collected_parts, ignore_index=True)

    all_stage_rows = (
        all_stage_rows
        .drop_duplicates(subset=["_stage_row_id"])
        .sort_values(["_stage_time", "_stage_row_id"])
        .reset_index(drop=True)
    )

    stage_sequence = "".join(all_stage_rows["_stage"].astype(str).tolist())

    features = _empty_stage_minute_features()
    features["stage"] = stage_sequence

    # Dummy columns: whether the letter exists in the final stage sequence.
    features["dummy_A"] = int("A" in stage_sequence)
    features["dummy_B"] = int("B" in stage_sequence)
    features["dummy_W"] = int("W" in stage_sequence)

    # Stage_time_* columns: duration in seconds, clipped to the 1-minute bar.
    time_features = calculate_stage_time_seconds_for_minute(
        all_stage_rows=all_stage_rows,
        minute_start=minute_start,
        minute_end=minute_end,
    )

    features.update(time_features)

    return features


def build_minute_stage_sequences(deal_raw: pd.DataFrame, stage_book: pd.DataFrame) -> pd.DataFrame:
    """
    Create a 1-minute dataframe with:
        stage
        Stage_time_A, Stage_time_B, Stage_time_W  # seconds
        dummy_A, dummy_B, dummy_W

    The index is created_at floored to the minute.
    """
    stage_feature_cols = [
        "stage",
        "Stage_time_A",
        "Stage_time_B",
        "Stage_time_W",
        "dummy_A",
        "dummy_B",
        "dummy_W",
    ]

    if stage_book is None or stage_book.empty:
        out = pd.DataFrame(columns=stage_feature_cols)
        out.index.name = "created_at"
        return out

    required_deal_cols = ["created_at", "target_date", DEAL_TURNOVER_COL]
    missing = [c for c in required_deal_cols if c not in deal_raw.columns]
    if missing:
        raise ValueError(f"Cannot build stage sequences. deal_raw is missing: {missing}")

    deal_tmp = deal_raw.copy()
    deal_tmp["_deal_volume_key"] = _normalize_int_like_key(deal_tmp[DEAL_TURNOVER_COL])

    if MATCH_STAGE_BY_SECURITY:
        if DEAL_SECURITY_COL not in deal_tmp.columns:
            raise ValueError(
                f"MATCH_STAGE_BY_SECURITY=True but deal column {DEAL_SECURITY_COL!r} is missing. "
                "Set MATCH_STAGE_BY_SECURITY=False or fix DEAL_SECURITY_COL."
            )
        deal_tmp["_deal_security_key"] = _normalize_int_like_key(deal_tmp[DEAL_SECURITY_COL])
    else:
        deal_tmp["_deal_security_key"] = "ALL"

    deal_tmp["_minute_time"] = deal_tmp["created_at"].dt.floor("min")

    match_lookup, day_context_lookup = build_stage_lookups(stage_book)

    rows = []
    for minute_time, minute_deals in deal_tmp.groupby("_minute_time", sort=True):
        stage_features = build_stage_sequence_for_minute(
            minute_deals,
            match_lookup=match_lookup,
            day_context_lookup=day_context_lookup,
        )
        row = {"created_at": minute_time}
        row.update(stage_features)
        rows.append(row)

    minute_stage = pd.DataFrame(rows)
    if minute_stage.empty:
        out = pd.DataFrame(columns=stage_feature_cols)
        out.index.name = "created_at"
        return out

    # Make sure all expected columns exist.
    for col in stage_feature_cols:
        if col not in minute_stage.columns:
            if col == "stage":
                minute_stage[col] = ""
            else:
                minute_stage[col] = 0

    minute_stage = minute_stage.set_index("created_at").sort_index()
    minute_stage.index.name = "created_at"

    print("Minute stage rows:", len(minute_stage))
    print("Minutes with non-empty stage sequence:", int((minute_stage["stage"] != "").sum()))
    print(
        "Max A/B/W stage time in one minute, seconds:",
        float(
            minute_stage[["Stage_time_A", "Stage_time_B", "Stage_time_W"]]
            .sum(axis=1)
            .max()
        ) if len(minute_stage) else 0.0
    )

    return minute_stage[stage_feature_cols]


# ============================================================
# LOAD AND BUILD 1-MINUTE DATA FOR THE FULL FILE
# ============================================================

def load_and_prepare_minute_data(deal_path, start_date=None, end_date=None, stage_book_path=None):
    deal_raw = pd.read_csv(deal_path)

    print("Raw loaded shape:", deal_raw.shape)

    deal_raw = deal_raw[deal_raw["jumbo"] == 0].copy()

    deal_raw["price"] = pd.to_numeric(deal_raw["price"], errors="coerce")
    deal_raw["qty"] = pd.to_numeric(deal_raw["qty"], errors="coerce")
    deal_raw["created_at"] = pd.to_datetime(deal_raw["created_at"], errors="coerce")

    deal_raw = deal_raw.dropna(
        subset=["created_at", "price", "qty"]
    ).copy()

    if deal_raw.empty:
        raise ValueError("No valid rows after jumbo/date/price/qty cleaning.")

    full_raw_start = deal_raw["created_at"].min()
    full_raw_end = deal_raw["created_at"].max()

    print("After jumbo/date/price/qty cleaning:", deal_raw.shape)
    print("Full raw date range before selected-date filter:")
    print(full_raw_start, "until", full_raw_end)

    # ========================================================
    # OPTIONAL SELECTED DATE RANGE FILTER
    #
    # This makes the pipeline process only the requested period,
    # for example 2026-01-05 until 2026-03-02.
    # ========================================================

    if start_date is not None:
        start_ts = pd.Timestamp(start_date).normalize()
        deal_raw = deal_raw[
            deal_raw["created_at"].dt.normalize() >= start_ts
        ].copy()

    if end_date is not None:
        end_ts = pd.Timestamp(end_date).normalize()
        deal_raw = deal_raw[
            deal_raw["created_at"].dt.normalize() <= end_ts
        ].copy()

    if deal_raw.empty:
        raise ValueError(
            "No raw rows found inside selected date range. "
            f"Selected range: {start_date} until {end_date}. "
            f"Full raw file range: {full_raw_start} until {full_raw_end}. "
            "Check that deal_path points to the correct CSV file."
        )

    deal_raw = deal_raw.sort_values("created_at").reset_index(drop=True)

    print("\nAfter selected-date filter:", deal_raw.shape)
    print("Selected raw date range before trading-hours filter:")
    print(deal_raw["created_at"].min(), "until", deal_raw["created_at"].max())

    # ========================================================
    # APPLY DATE-SPECIFIC TRADING-HOURS RULES
    # ========================================================

    deal_raw = filter_trading_hours(deal_raw)

    if deal_raw.empty:
        raise ValueError("No rows left after applying trading-hours filter.")

    print("\nAfter trading-hours filter:", deal_raw.shape)
    print("Raw date range after trading-hours filter:")
    print(deal_raw["created_at"].min(), "until", deal_raw["created_at"].max())

    print("\nRaw deal rows per target_date after trading-hours filter:")
    display(
        deal_raw
        .groupby("target_date")
        .size()
        .rename("raw_rows")
        .reset_index()
        .sort_values("target_date")
    )

    # ========================================================
    # RAW DEAL FEATURES
    # ========================================================

    deal_raw["Vpt"] = deal_raw["price"] * deal_raw["qty"]

    # Important:
    # U/D must be calculated inside each trading day only.
    # This prevents first trade of new day comparing to last trade of previous day.
    deal_raw["raw_price_diff"] = (
        deal_raw
        .groupby("target_date")["price"]
        .diff()
    )

    deal_raw["D"] = (deal_raw["raw_price_diff"] < 0).astype(int) * -1
    deal_raw["U"] = (deal_raw["raw_price_diff"] > 0).astype(int)

    # ========================================================
    # BOOK-STAGE SEQUENCE PER MINUTE
    #
    # This creates a minute-level ordered stage sequence using:
    #   deal[turnover] == df_Stage_Book[total_volume]
    # plus same day and optionally same security.
    # ========================================================

    if USE_STAGE_BOOK:
        stage_book = load_and_prepare_stage_book(
            stage_book_path=stage_book_path,
            start_date=start_date,
            end_date=end_date,
        )
        minute_stage = build_minute_stage_sequences(deal_raw, stage_book)
    else:
        minute_stage = pd.DataFrame(columns=["stage"])
        minute_stage.index.name = "created_at"

    # ========================================================
    # AGGREGATE TO 1-MINUTE
    # ========================================================

    deal = deal_raw.set_index("created_at").sort_index()

    # First trade price per trading day after trading-hours filter
    day_open_price = (
        deal_raw
        .groupby("target_date")["price"]
        .first()
    )

    minute = deal.resample("1min").agg(
        qty_sum=("qty", "sum"),
        value_sum=("Vpt", "sum"),
        deals_count=("price", "count"),
        count_U=("U", lambda s: int((s == 1).sum())),
        count_D=("D", lambda s: int((s == -1).sum())),
        price_1m=("price", "last"),
    )

    # Remove empty minutes created by resample
    minute = minute[minute["qty_sum"] != 0].copy()

    if minute.empty:
        raise ValueError("No 1-minute rows were created. Check your input data.")

    # Join the ordered book-stage sequence and stage features into the minute dataframe.
    # Empty string means no matching book stages were found for this minute.
    stage_feature_cols = [
        "stage",
        "Stage_time_A",
        "Stage_time_B",
        "Stage_time_W",
        "dummy_A",
        "dummy_B",
        "dummy_W",
    ]

    if USE_STAGE_BOOK and minute_stage is not None and not minute_stage.empty:
        minute = minute.join(minute_stage[stage_feature_cols], how="left")
    else:
        for col in stage_feature_cols:
            if col == "stage":
                minute[col] = ""
            else:
                minute[col] = 0

    minute["stage"] = minute["stage"].fillna("")

    for col in ["Stage_time_A", "Stage_time_B", "Stage_time_W"]:
        minute[col] = pd.to_numeric(minute[col], errors="coerce").fillna(0.0)

    for col in ["dummy_A", "dummy_B", "dummy_W"]:
        minute[col] = pd.to_numeric(minute[col], errors="coerce").fillna(0).astype(int)

    # Safety check: A/B/W seconds must not exceed 60 seconds in a 1-minute bar.
    max_extreme_stage_time = minute[["Stage_time_A", "Stage_time_B", "Stage_time_W"]].sum(axis=1).max()
    print("Max Stage_time_A+B+W in one minute, seconds:", max_extreme_stage_time)

    minute["target_date"] = minute.index.normalize()

    # ========================================================
    # MINUTE FEATURES
    # ========================================================

    minute["diff"] = minute["count_U"] - minute["count_D"]

    minute["vwap_1m"] = minute["value_sum"] / minute["qty_sum"]

    # Important:
    # price_diff_1m should reset each trading day.
    minute["price_diff_1m"] = (
        minute
        .groupby("target_date")["price_1m"]
        .diff()
    )

    price_diff_mean = minute["price_diff_1m"].mean()
    price_diff_std = minute["price_diff_1m"].std()

    if pd.isna(price_diff_std) or price_diff_std == 0:
        minute["z_score"] = 0
    else:
        minute["z_score"] = (
            minute["price_diff_1m"] - price_diff_mean
        ) / price_diff_std

    minute["z_score"] = minute["z_score"].replace(
        [np.inf, -np.inf],
        np.nan
    )

    minute["z_score"] = minute["z_score"].fillna(0)

    # Important:
    # vwap_slope_1m should reset each trading day.
    minute["vwap_slope_1m"] = (
        minute
        .groupby("target_date")["vwap_1m"]
        .diff()
    )

    minute["day_open_price"] = minute["target_date"].map(day_open_price)

    minute["pct_change"] = (
        minute["price_1m"] / minute["day_open_price"]
    ) - 1

    # ========================================================
    # DAILY-SAFE 1H ROLLING VWAP
    #
    # This resets every trading day.
    # No leakage from previous day.
    # ========================================================

    rolling_value_sum_1h = (
        minute
        .groupby("target_date")["value_sum"]
        .rolling(60, min_periods=60)
        .sum()
        .reset_index(level=0, drop=True)
    )

    rolling_qty_sum_1h = (
        minute
        .groupby("target_date")["qty_sum"]
        .rolling(60, min_periods=60)
        .sum()
        .reset_index(level=0, drop=True)
    )

    minute["vwap_rolling_1h"] = rolling_value_sum_1h / rolling_qty_sum_1h

    # ========================================================
    # FINAL COLUMNS
    # ========================================================

    minute = minute[
        [
            "pct_change",
            "count_U",
            "count_D",
            "diff",
            "z_score",
            "price_diff_1m",
            "price_1m",
            "vwap_rolling_1h",
            "vwap_1m",
            "vwap_slope_1m",
            "qty_sum",
            "value_sum",
            "deals_count",
            "stage",
            "Stage_time_A",
            "Stage_time_B",
            "Stage_time_W",
            "dummy_A",
            "dummy_B",
            "dummy_W",
        ]
    ].copy()

    minute.index.name = "created_at"

    print("\nMinute shape:", minute.shape)
    print("Minute date range:")
    print(minute.index.min(), "until", minute.index.max())

    print("\nMinute rows per target_date:")
    minute_rows_per_day = (
        minute
        .assign(target_date=minute.index.normalize())
        .groupby("target_date")
        .size()
        .rename("minute_rows")
        .reset_index()
        .sort_values("target_date")
    )

    display(minute_rows_per_day)

    return minute


# ============================================================
# MANN-KENDALL FUNCTIONS
# ============================================================

def mann_kendall_search_windows(
    data,
    min_periods=25,
    max_periods=100,
    alpha=0.05,
    min_abs_tau=0.35,
    min_abs_change_pct=0.3,
    keep_only_significant=True,
):
    df = data.copy()
    df = df.sort_values("created_at").reset_index(drop=True)

    results = []
    n = len(df)

    for start_idx in range(n):
        for window_size in range(min_periods, max_periods + 1):
            end_idx = start_idx + window_size

            if end_idx > n:
                break

            g = df.iloc[start_idx:end_idx].copy()

            if len(g) < min_periods:
                continue

            x_time = (
                g["created_at"] - g["created_at"].min()
            ).dt.total_seconds()

            y_price = g["vwap"]

            tau, p_value = kendalltau(
                x_time,
                y_price,
                nan_policy="omit"
            )

            if pd.isna(tau) or pd.isna(p_value):
                continue

            start_vwap = g["vwap"].iloc[0]
            end_vwap = g["vwap"].iloc[-1]
            change = end_vwap - start_vwap

            if start_vwap == 0 or pd.isna(start_vwap):
                change_pct = pd.NA
            else:
                change_pct = (end_vwap / start_vwap - 1) * 100

            # ====================================================
            # TREND ACCEPTANCE FILTERS
            #
            # A window is accepted as an up/down trend only if:
            # 1) p_value < alpha                     -> statistically significant
            # 2) tau > 0 for uptrend / tau < 0       -> correct direction
            # 3) abs(tau) >= min_abs_tau             -> strong enough monotonic trend
            # 4) abs(change_pct) >= min_abs_change_pct -> large enough VWAP move
            #
            # Example:
            # min_abs_change_pct = 0.3 means at least +0.3% for uptrend
            # or at most -0.3% for downtrend.
            # ====================================================

            is_significant = p_value < alpha
            is_strong_enough = abs(tau) >= min_abs_tau

            if pd.isna(change_pct):
                is_large_enough = False
            else:
                is_large_enough = abs(change_pct) >= min_abs_change_pct

            is_valid_trend = (
                is_significant
                and is_strong_enough
                and is_large_enough
                and tau != 0
            )

            if is_valid_trend:
                if tau > 0 and change_pct > 0:
                    trend = "increasing"
                elif tau < 0 and change_pct < 0:
                    trend = "decreasing"
                else:
                    # Direction mismatch:
                    # tau says one direction but start/end change_pct says another.
                    # Treat as no clean trend.
                    trend = "no significant trend"
                    is_valid_trend = False
            else:
                trend = "no significant trend"

            mk_score = tau if is_valid_trend else 0

            if keep_only_significant and not is_valid_trend:
                continue

            results.append(
                {
                    "window_start": g["created_at"].iloc[0],
                    "window_end": g["created_at"].iloc[-1],
                    "start_idx": start_idx,
                    "end_idx": end_idx - 1,
                    "window_size": window_size,
                    "n_points": len(g),
                    "tau": tau,
                    "p_value": p_value,
                    "mk_score": mk_score,
                    "trend": trend,
                    "start_vwap": start_vwap,
                    "end_vwap": end_vwap,
                    "change": change,
                    "change_pct": change_pct,
                    "deals_count": g["deals_count"].sum(),
                    "total_qty": g["qty_sum"].sum(),
                }
            )

    result_df = pd.DataFrame(results)

    if result_df.empty:
        return result_df

    result_df = result_df.sort_values(
        by=["p_value", "window_size"],
        ascending=[True, False],
    ).reset_index(drop=True)

    return result_df


def get_best_trend_windows(trend_df, top_n=10, allow_overlap=False):
    if trend_df.empty:
        return trend_df.copy()

    df = trend_df.copy()
    df["abs_tau"] = df["tau"].abs()

    df = df.sort_values(
        by=["p_value", "abs_tau", "window_size"],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    if allow_overlap:
        return df.head(top_n).reset_index(drop=True)

    selected = []

    for _, row in df.iterrows():
        current_start = row["window_start"]
        current_end = row["window_end"]

        overlaps = False

        for chosen in selected:
            chosen_start = chosen["window_start"]
            chosen_end = chosen["window_end"]

            if not (current_end < chosen_start or current_start > chosen_end):
                overlaps = True
                break

        if not overlaps:
            selected.append(row)

        if len(selected) >= top_n:
            break

    if len(selected) == 0:
        return pd.DataFrame(columns=df.columns)

    return pd.DataFrame(selected).reset_index(drop=True)



def adjust_best_trend_windows_to_extreme(
    best_windows,
    minute_day,
    price_col="vwap_1m",
    min_adjusted_points=15,
    keep_original_if_too_short=True,
):
    """
    Two-stage trend window adjustment.

    Stage 1:
        best_windows already contains statistically selected Mann-Kendall windows.

    Stage 2:
        For each selected MK window:
            increasing -> adjust window_end to local maximum inside original MK window
            decreasing -> adjust window_end to local minimum inside original MK window

    Important:
        This changes the actual window_end used later by fill_best_trend_windows_gaps()
        and create_y_for_day(), so it changes the final Y labels.

    Notes:
        - tau and p_value remain from the original statistical MK window.
        - original_window_end and original_window_size are preserved for debugging.
        - adjusted_change_pct is recalculated based on the selected price_col.
    """

    if best_windows.empty:
        return best_windows.copy()

    if minute_day.empty:
        return best_windows.copy()

    df = best_windows.copy()
    minute_tmp = minute_day.copy()

    # Ensure minute_tmp has a created_at column
    if "created_at" not in minute_tmp.columns:
        minute_tmp = minute_tmp.reset_index()

        if "created_at" not in minute_tmp.columns:
            first_col = minute_tmp.columns[0]
            minute_tmp = minute_tmp.rename(columns={first_col: "created_at"})

    minute_tmp["created_at"] = pd.to_datetime(
        minute_tmp["created_at"],
        errors="coerce"
    )

    minute_tmp = minute_tmp.dropna(subset=["created_at"]).copy()
    minute_tmp = minute_tmp.sort_values("created_at").reset_index(drop=True)

    # If requested price_col does not exist, fallback safely
    if price_col not in minute_tmp.columns:
        if "vwap_1m" in minute_tmp.columns:
            price_col = "vwap_1m"
        elif "price_1m" in minute_tmp.columns:
            price_col = "price_1m"
        else:
            raise ValueError(
                "Could not adjust trend end. Missing price column. "
                f"Requested price_col={price_col}, and neither vwap_1m nor price_1m exists."
            )

    # Map created_at to integer position for adjusted start/end idx
    time_to_pos = {
        ts: pos
        for pos, ts in enumerate(minute_tmp["created_at"])
    }

    adjusted_rows = []

    for _, row in df.iterrows():
        row_dict = row.to_dict()

        window_start = pd.to_datetime(row_dict.get("window_start"), errors="coerce")
        window_end = pd.to_datetime(row_dict.get("window_end"), errors="coerce")
        trend = str(row_dict.get("trend", "")).strip().lower()

        # Preserve original MK window information
        row_dict["original_window_start"] = window_start
        row_dict["original_window_end"] = window_end
        row_dict["original_window_size"] = row_dict.get("window_size", np.nan)
        row_dict["original_n_points"] = row_dict.get("n_points", np.nan)
        row_dict["original_end_vwap"] = row_dict.get("end_vwap", np.nan)
        row_dict["original_change"] = row_dict.get("change", np.nan)
        row_dict["original_change_pct"] = row_dict.get("change_pct", np.nan)
        row_dict["original_deals_count"] = row_dict.get("deals_count", np.nan)
        row_dict["original_total_qty"] = row_dict.get("total_qty", np.nan)

        row_dict["adjustment_applied"] = False
        row_dict["adjustment_reason"] = "not_adjusted"
        row_dict["adjust_price_col"] = price_col

        if pd.isna(window_start) or pd.isna(window_end):
            row_dict["adjustment_reason"] = "bad_window_dates"
            adjusted_rows.append(row_dict)
            continue

        if trend not in ["increasing", "decreasing"]:
            row_dict["adjustment_reason"] = "not_increasing_or_decreasing"
            adjusted_rows.append(row_dict)
            continue

        # Original statistical MK window data
        window_data = minute_tmp[
            (minute_tmp["created_at"] >= window_start)
            & (minute_tmp["created_at"] <= window_end)
        ].copy()

        window_data = window_data.dropna(subset=[price_col]).copy()

        if window_data.empty:
            row_dict["adjustment_reason"] = "empty_window_data"
            adjusted_rows.append(row_dict)
            continue

        # Find peak/trough inside original MK window
        if trend == "increasing":
            extreme_pos = window_data[price_col].idxmax()
            adjusted_end = window_data.loc[extreme_pos, "created_at"]
            adjusted_end_value = window_data.loc[extreme_pos, price_col]
            row_dict["adjustment_reason"] = "adjusted_to_local_max"

        else:
            extreme_pos = window_data[price_col].idxmin()
            adjusted_end = window_data.loc[extreme_pos, "created_at"]
            adjusted_end_value = window_data.loc[extreme_pos, price_col]
            row_dict["adjustment_reason"] = "adjusted_to_local_min"

        adjusted_window_data = window_data[
            (window_data["created_at"] >= window_start)
            & (window_data["created_at"] <= adjusted_end)
        ].copy()

        adjusted_points = len(adjusted_window_data)

        # If the extreme is at the very beginning or the adjusted window is too short,
        # optionally keep the original MK window.
        if adjusted_points < min_adjusted_points:
            if keep_original_if_too_short:
                row_dict["adjustment_applied"] = False
                row_dict["adjustment_reason"] = (
                    f"adjusted_window_too_short_keep_original_{adjusted_points}_points"
                )
                adjusted_rows.append(row_dict)
                continue
            else:
                row_dict["adjustment_applied"] = False
                row_dict["adjustment_reason"] = (
                    f"adjusted_window_too_short_rejected_{adjusted_points}_points"
                )
                # Mark as no significant trend if user chooses to reject in the future
                row_dict["trend"] = "no significant trend"
                adjusted_rows.append(row_dict)
                continue

        # Recalculate adjusted stats for the price_col used for endpoint adjustment
        adjusted_start_value = adjusted_window_data[price_col].iloc[0]
        adjusted_end_value = adjusted_window_data[price_col].iloc[-1]
        adjusted_change = adjusted_end_value - adjusted_start_value

        if pd.isna(adjusted_start_value) or adjusted_start_value == 0:
            adjusted_change_pct = pd.NA
        else:
            adjusted_change_pct = (adjusted_end_value / adjusted_start_value - 1) * 100

        # Recalculate adjusted volume/deals only for the shortened label window
        adjusted_deals_count = (
            adjusted_window_data["deals_count"].sum()
            if "deals_count" in adjusted_window_data.columns
            else np.nan
        )

        adjusted_total_qty = (
            adjusted_window_data["qty_sum"].sum()
            if "qty_sum" in adjusted_window_data.columns
            else np.nan
        )

        # Update actual window columns used downstream for Y creation
        row_dict["window_end"] = adjusted_end
        row_dict["end_idx"] = time_to_pos.get(adjusted_end, row_dict.get("end_idx", np.nan))
        row_dict["window_size"] = adjusted_points
        row_dict["n_points"] = adjusted_points

        # Keep original tau/p_value, but update practical window diagnostics
        if price_col == "vwap_1m":
            row_dict["end_vwap"] = adjusted_end_value
            row_dict["change"] = adjusted_change
            row_dict["change_pct"] = adjusted_change_pct

        row_dict["deals_count"] = adjusted_deals_count
        row_dict["total_qty"] = adjusted_total_qty

        # Add explicit adjusted diagnostics
        row_dict["adjustment_applied"] = True
        row_dict["adjusted_window_start"] = window_start
        row_dict["adjusted_window_end"] = adjusted_end
        row_dict["adjusted_window_size"] = adjusted_points
        row_dict["adjusted_start_value"] = adjusted_start_value
        row_dict["adjusted_end_value"] = adjusted_end_value
        row_dict["adjusted_change"] = adjusted_change
        row_dict["adjusted_change_pct"] = adjusted_change_pct

        adjusted_rows.append(row_dict)

    adjusted_df = pd.DataFrame(adjusted_rows)

    if adjusted_df.empty:
        return adjusted_df

    adjusted_df["window_start"] = pd.to_datetime(
        adjusted_df["window_start"],
        errors="coerce"
    )

    adjusted_df["window_end"] = pd.to_datetime(
        adjusted_df["window_end"],
        errors="coerce"
    )

    adjusted_df = adjusted_df.sort_values(
        "window_start"
    ).reset_index(drop=True)

    return adjusted_df



def add_f1_f2_counts_to_windows(best_windows, marker_points_f1, marker_points_f2):
    if best_windows.empty:
        return best_windows.copy()

    df = best_windows.copy()

    f1_index = pd.to_datetime(marker_points_f1.index)
    f2_index = pd.to_datetime(marker_points_f2.index)

    f1_counts = []
    f2_counts = []

    for _, row in df.iterrows():
        start = row["window_start"]
        end = row["window_end"]

        f1_count = ((f1_index >= start) & (f1_index <= end)).sum()
        f2_count = ((f2_index >= start) & (f2_index <= end)).sum()

        f1_counts.append(int(f1_count))
        f2_counts.append(int(f2_count))

    df["f1_count"] = f1_counts
    df["f2_count"] = f2_counts
    df["f_total"] = df["f1_count"] + df["f2_count"]

    return df


# ============================================================
# BUILD f1/f2 MARKERS FOR ONE DAY
# ============================================================

def build_marker_points(minute_day):
    f1 = (
        (minute_day["count_U"] >= minute_day["count_U"].quantile(0.9))
        & (minute_day["vwap_slope_1m"] >= minute_day["vwap_slope_1m"].quantile(0.9))
        & (minute_day["qty_sum"] > minute_day["qty_sum"].quantile(0.7))
        & (minute_day["z_score"] >= 1)
        & (minute_day["diff"] >= minute_day["diff"].quantile(0.95))
    )

    f2 = (
        (minute_day["count_D"] >= minute_day["count_D"].quantile(0.9))
        & (minute_day["vwap_slope_1m"] <= minute_day["vwap_slope_1m"].quantile(0.1))
        & (minute_day["qty_sum"] > minute_day["qty_sum"].quantile(0.7))
        & (minute_day["z_score"] <= -1)
        & (minute_day["diff"] <= minute_day["diff"].quantile(0.05))
    )

    marker_points_f1 = minute_day[f1].copy()
    marker_points_f1["marker_price"] = marker_points_f1["vwap_1m"]

    marker_points_f2 = minute_day[f2].copy()
    marker_points_f2["marker_price"] = marker_points_f2["vwap_1m"]

    return marker_points_f1, marker_points_f2


# ============================================================
# FILL GAPS IN best_trend_windows
# ============================================================

def fill_best_trend_windows_gaps(best_trend_windows, minute_day):
    df = best_trend_windows.copy()
    minute_tmp = minute_day.copy()

    if "created_at" not in minute_tmp.columns:
        minute_tmp = minute_tmp.reset_index()

        if "created_at" not in minute_tmp.columns:
            first_col = minute_tmp.columns[0]
            minute_tmp = minute_tmp.rename(columns={first_col: "created_at"})

    minute_tmp["created_at"] = pd.to_datetime(
        minute_tmp["created_at"],
        errors="coerce"
    )

    first_created_at = minute_tmp["created_at"].min()
    last_created_at = minute_tmp["created_at"].max()

    base_cols = [
        "window_start",
        "window_end",
        "start_idx",
        "end_idx",
        "window_size",
        "n_points",
        "tau",
        "p_value",
        "mk_score",
        "trend",
        "start_vwap",
        "end_vwap",
        "change",
        "change_pct",
        "deals_count",
        "total_qty",
        "abs_tau",
        "f1_count",
        "f2_count",
        "f_total",
    ]

    if df.empty:
        return pd.DataFrame(
            [
                {
                    "window_start": first_created_at,
                    "window_end": last_created_at,
                    "trend": "no significant trend",
                }
            ],
            columns=base_cols
        ).dropna(axis=1, how="all")

    df["window_start"] = pd.to_datetime(df["window_start"], errors="coerce")
    df["window_end"] = pd.to_datetime(df["window_end"], errors="coerce")

    df = df.sort_values("window_start").reset_index(drop=True)

    new_rows = []

    first_window_start = df.loc[0, "window_start"]

    if pd.notna(first_created_at) and pd.notna(first_window_start):
        if first_created_at < first_window_start:
            gap_row = df.iloc[0].to_dict()
            gap_row["window_start"] = first_created_at
            gap_row["window_end"] = first_window_start - pd.Timedelta(minutes=1)
            gap_row["trend"] = "no significant trend"
            new_rows.append(gap_row)

    for i in range(len(df) - 1):
        current_row = df.loc[i]
        next_row = df.loc[i + 1]

        current_end = current_row["window_end"]
        next_start = next_row["window_start"]

        new_rows.append(current_row.to_dict())

        gap = next_start - current_end

        if gap > pd.Timedelta(minutes=1):
            gap_row = current_row.to_dict()
            gap_row["window_start"] = current_end + pd.Timedelta(minutes=1)
            gap_row["window_end"] = next_start - pd.Timedelta(minutes=1)
            gap_row["trend"] = "no significant trend"
            new_rows.append(gap_row)

    new_rows.append(df.iloc[-1].to_dict())

    last_window_end = df["window_end"].max()

    if pd.notna(last_window_end) and pd.notna(last_created_at):
        if last_window_end < last_created_at:
            final_gap_row = df.iloc[-1].to_dict()
            final_gap_row["window_start"] = last_window_end + pd.Timedelta(minutes=1)
            final_gap_row["window_end"] = last_created_at
            final_gap_row["trend"] = "no significant trend"
            new_rows.append(final_gap_row)

    filled = pd.DataFrame(new_rows)
    filled = filled.sort_values("window_start").reset_index(drop=True)

    return filled


# ============================================================
# CREATE Y FOR ONE DAY
# ============================================================

def get_y_value(trend, definition_type):
    trend = str(trend).strip().lower()

    if trend == "increasing":
        return 2 if definition_type == 2 else 1
    elif trend == "decreasing":
        return -2 if definition_type == 2 else -1
    elif trend == "no significant trend":
        return 0
    else:
        return 0


def assign_y_in_range(df, start_time, end_time, y_value):
    if pd.isna(start_time) or pd.isna(end_time):
        return df

    if end_time < start_time:
        return df

    mask = (
        (df["created_at"] >= start_time)
        & (df["created_at"] <= end_time)
    )

    df.loc[mask, "Y"] = y_value

    return df


def create_y_for_day(minute_day, best_trend_windows_filled, fill_unclassified=True):
    minute_y = minute_day.copy()
    windows = best_trend_windows_filled.copy()

    if "created_at" not in minute_y.columns:
        minute_y = minute_y.reset_index()

        if "created_at" not in minute_y.columns:
            first_col = minute_y.columns[0]
            minute_y = minute_y.rename(columns={first_col: "created_at"})

    minute_y["created_at"] = pd.to_datetime(
        minute_y["created_at"],
        errors="coerce"
    )

    minute_y = minute_y.sort_values("created_at").reset_index(drop=True)

    if windows.empty:
        minute_y["Y"] = 0 if fill_unclassified else np.nan
        return minute_y.set_index("created_at")

    windows["window_start"] = pd.to_datetime(
        windows["window_start"],
        errors="coerce"
    )

    windows["window_end"] = pd.to_datetime(
        windows["window_end"],
        errors="coerce"
    )

    windows = windows.sort_values("window_start").reset_index(drop=True)

    minute_y["Y"] = np.nan
    ten_min = pd.Timedelta(minutes=10)

    for i in range(len(windows) - 1):
        current_start = windows.loc[i, "window_start"]
        next_start = windows.loc[i + 1, "window_start"]
        current_trend = windows.loc[i, "trend"]

        def2_start = current_start - ten_min
        def2_end = min(
            current_start + ten_min,
            next_start - ten_min
        )

        y_def2 = get_y_value(current_trend, definition_type=2)
        minute_y = assign_y_in_range(
            minute_y,
            def2_start,
            def2_end,
            y_def2
        )

        if def2_end == current_start + ten_min:
            def1_start = current_start + ten_min
            def1_end = next_start - ten_min

            y_def1 = get_y_value(current_trend, definition_type=1)

            minute_y = assign_y_in_range(
                minute_y,
                def1_start,
                def1_end,
                y_def1
            )

    last_i = len(windows) - 1

    last_start = windows.loc[last_i, "window_start"]
    last_end = windows.loc[last_i, "window_end"]
    last_trend = windows.loc[last_i, "trend"]

    last_def2_start = last_start - ten_min
    last_def2_end = min(
        last_start + ten_min,
        last_end - ten_min
    )

    y_last_def2 = get_y_value(last_trend, definition_type=2)

    minute_y = assign_y_in_range(
        minute_y,
        last_def2_start,
        last_def2_end,
        y_last_def2
    )

    if last_def2_end == last_start + ten_min:
        last_def1_start = last_start + ten_min
        last_def1_end = last_end - ten_min

        y_last_def1 = get_y_value(last_trend, definition_type=1)

        minute_y = assign_y_in_range(
            minute_y,
            last_def1_start,
            last_def1_end,
            y_last_def1
        )

    if not minute_y.empty:
        last_created_at = minute_y["created_at"].max()
        final_10_min_start = last_created_at - ten_min

        minute_y = assign_y_in_range(
            minute_y,
            final_10_min_start,
            last_created_at,
            0
        )

    if fill_unclassified:
        minute_y["Y"] = minute_y["Y"].fillna(0)

    return minute_y.set_index("created_at")


# ============================================================
# PROCESS ONE DAY
# ============================================================

def process_one_day(minute, target_date):
    target_ts = pd.Timestamp(target_date).normalize()

    minute_day = minute[
        minute.index.normalize() == target_ts
    ].copy()

    if minute_day.empty:
        return None, pd.DataFrame(), {
            "date": target_ts.date(),
            "status": "skipped_no_minute_rows",
            "minute_rows": 0,
            "best_windows": 0,
        }

    if len(minute_day) < min_periods:
        minute_day["Y"] = 0

        return minute_day, pd.DataFrame(), {
            "date": target_ts.date(),
            "status": "not_enough_rows_Y_set_to_0",
            "minute_rows": len(minute_day),
            "best_windows": 0,
        }

    marker_points_f1, marker_points_f2 = build_marker_points(minute_day)

    minute_vwap = minute_day.reset_index().copy()

    if "created_at" not in minute_vwap.columns:
        first_col = minute_vwap.columns[0]
        minute_vwap = minute_vwap.rename(columns={first_col: "created_at"})

    minute_vwap = minute_vwap.rename(columns={"vwap_1m": "vwap"})

    minute_vwap = minute_vwap[
        [
            "created_at",
            "vwap",
            "qty_sum",
            "value_sum",
            "deals_count",
            "pct_change",
            "count_U",
            "count_D",
            "diff",
            "z_score",
            "vwap_slope_1m",
        ]
    ].copy()

    minute_vwap = minute_vwap.dropna(
        subset=["created_at", "vwap"]
    ).copy()

    minute_vwap = minute_vwap.sort_values("created_at").reset_index(drop=True)

    if len(minute_vwap) < min_periods:
        minute_day["Y"] = 0

        return minute_day, pd.DataFrame(), {
            "date": target_ts.date(),
            "status": "not_enough_vwap_rows_Y_set_to_0",
            "minute_rows": len(minute_day),
            "best_windows": 0,
        }

    trend_sections = mann_kendall_search_windows(
        minute_vwap,
        min_periods=min_periods,
        max_periods=max_periods,
        alpha=alpha,
        min_abs_tau=min_abs_tau,
        min_abs_change_pct=min_abs_change_pct,
        keep_only_significant=True,
    )

    best_trend_windows = get_best_trend_windows(
        trend_sections,
        top_n=top_n_best_windows,
        allow_overlap=False,
    )

    # ========================================================
    # TWO-STAGE METHOD
    #
    # Stage 1:
    #   best_trend_windows = statistically selected MK windows
    #
    # Stage 2:
    #   adjust window_end to local max/min inside the selected MK window
    #
    # This adjustment happens BEFORE:
    #   - f1/f2 counts
    #   - gap filling
    #   - Y creation
    #
    # Therefore the final Y labels use the adjusted windows.
    # ========================================================

    best_trend_windows_original = best_trend_windows.copy()

    if ADJUST_TREND_END_TO_EXTREME and not best_trend_windows.empty:
        best_trend_windows = adjust_best_trend_windows_to_extreme(
            best_windows=best_trend_windows,
            minute_day=minute_day,
            price_col=TREND_END_ADJUST_PRICE_COL,
            min_adjusted_points=MIN_ADJUSTED_WINDOW_POINTS,
            keep_original_if_too_short=KEEP_ORIGINAL_WINDOW_IF_ADJUSTED_TOO_SHORT,
        )

    best_trend_windows = add_f1_f2_counts_to_windows(
        best_trend_windows,
        marker_points_f1,
        marker_points_f2,
    )

    best_trend_windows_filled = fill_best_trend_windows_gaps(
        best_trend_windows,
        minute_day,
    )

    minute_y = create_y_for_day(
        minute_day,
        best_trend_windows_filled,
        fill_unclassified=FILL_UNCLASSIFIED_Y_WITH_ZERO,
    )

    minute_y["target_date"] = target_ts.date()
    minute_y["f1_flag"] = minute_y.index.isin(marker_points_f1.index).astype(int)
    minute_y["f2_flag"] = minute_y.index.isin(marker_points_f2.index).astype(int)

    best_trend_windows_filled["target_date"] = target_ts.date()

    status = "ok"

    if trend_sections.empty:
        status = "no_significant_trend_sections"
    elif best_trend_windows.empty:
        status = "no_best_windows"

    summary = {
        "date": target_ts.date(),
        "status": status,
        "minute_rows": len(minute_y),
        "f1_points": len(marker_points_f1),
        "f2_points": len(marker_points_f2),
        "trend_sections": len(trend_sections),
        "best_windows_before_adjustment": len(best_trend_windows_original),
        "best_windows_before_gap_fill": len(best_trend_windows),
        "adjustment_applied_count": (
            int(best_trend_windows["adjustment_applied"].sum())
            if "adjustment_applied" in best_trend_windows.columns
            else 0
        ),
        "windows_after_gap_fill": len(best_trend_windows_filled),
        "Y_nan_count": int(minute_y["Y"].isna().sum()),
    }

    return minute_y, best_trend_windows_filled, summary


# ============================================================
# PROCESS DATE RANGE / FULL DATASET
# ============================================================

def process_date_range(minute, start_date, end_date):
    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()

    all_dates = pd.Series(
        minute.index.normalize().unique()
    ).sort_values()

    dates_to_run = all_dates[
        (all_dates >= start_ts)
        & (all_dates <= end_ts)
    ]

    y_parts = []
    windows_parts = []
    summaries = []

    for d in dates_to_run:
        minute_y, windows_filled, summary = process_one_day(
            minute,
            d
        )

        summaries.append(summary)

        if minute_y is not None and not minute_y.empty:
            y_parts.append(minute_y)

        if windows_filled is not None and not windows_filled.empty:
            windows_parts.append(windows_filled)

        print(
            f"{summary['date']} | {summary['status']} | "
            f"minutes={summary['minute_rows']} | "
            f"windows={summary.get('windows_after_gap_fill', 0)} | "
            f"Y_NaN={summary.get('Y_nan_count', 0)}"
        )

    y_full = (
        pd.concat(y_parts).sort_index()
        if y_parts
        else pd.DataFrame()
    )

    best_trend_windows_full = (
        pd.concat(windows_parts).reset_index(drop=True)
        if windows_parts
        else pd.DataFrame()
    )

    run_summary_full = pd.DataFrame(summaries)

    return y_full, best_trend_windows_full, run_summary_full


# ============================================================
# RUN - CREATE Y FOR SELECTED DATE RANGE
# ============================================================

process_start = (
    pd.Timestamp(PROCESS_START_DATE).normalize()
    if PROCESS_START_DATE is not None
    else None
)

process_end = (
    pd.Timestamp(PROCESS_END_DATE).normalize()
    if PROCESS_END_DATE is not None
    else None
)

if process_start is not None and process_end is not None and process_start > process_end:
    raise ValueError(
        f"PROCESS_START_DATE {process_start.date()} is after "
        f"PROCESS_END_DATE {process_end.date()}"
    )

print("Requested processing range:", process_start.date(), "until", process_end.date())

# Load and prepare ONLY the selected date range.
minute = load_and_prepare_minute_data(
    deal_path=deal_path,
    start_date=process_start,
    end_date=process_end,
    stage_book_path=stage_book_path,
)

available_start = minute.index.min().normalize()
available_end = minute.index.max().normalize()

print("Available minute data after selected-date filter:", available_start, "until", available_end)
print("Processing SELECTED dataset:", process_start.date(), "until", process_end.date())

# 1) Keep selected minute dataframe
minute_full = minute.copy()

if minute_full.empty:
    raise ValueError(
        "No minute rows found inside selected date range: "
        f"{process_start.date()} until {process_end.date()}"
    )

# 2) Create Y only for selected date range
y_full, best_trend_windows_full, run_summary_full = process_date_range(
    minute=minute_full,
    start_date=process_start,
    end_date=process_end,
)

# 3) Add Y back to selected minute dataframe
if not y_full.empty:
    minute_full_with_y = minute_full.join(
        y_full[["Y", "target_date", "f1_flag", "f2_flag"]],
        how="left"
    )
else:
    minute_full_with_y = minute_full.copy()
    minute_full_with_y["Y"] = np.nan
    minute_full_with_y["target_date"] = np.nan
    minute_full_with_y["f1_flag"] = 0
    minute_full_with_y["f2_flag"] = 0

if FILL_UNCLASSIFIED_Y_WITH_ZERO:
    minute_full_with_y["Y"] = minute_full_with_y["Y"].fillna(0)

print("\nDone.")
print("minute_full shape:", minute_full.shape)
print("y_full shape:", y_full.shape)
print("minute_full_with_y shape:", minute_full_with_y.shape)
print("best_trend_windows_full shape:", best_trend_windows_full.shape)

print("\nY value counts for full dataset:")
if not y_full.empty:
    print(y_full["Y"].value_counts(dropna=False).sort_index())
else:
    print("No Y rows were created.")

# ============================================================
# SAVE OUTPUT
# ============================================================

output_file = "minute_full_with_y_adjusted_with_stage_time767012.csv"
minute_full_with_y.to_csv(output_file, encoding="utf-8-sig")
print("Saved minute_full_with_y with stage + Stage_time_* + dummy columns to:", output_file)

# Optional extra saves
# minute_full.to_csv("minute_full_2026_01_05_to_2026_03_02.csv")
# y_full.to_csv("y_full_adjusted_2026_01_05_to_2026_03_02.csv")
# best_trend_windows_full.to_csv("best_trend_windows_full_adjusted_2026_01_05_to_2026_03_02.csv", index=False)
# run_summary_full.to_csv("run_summary_full_adjusted_2026_01_05_to_2026_03_02.csv", index=False)

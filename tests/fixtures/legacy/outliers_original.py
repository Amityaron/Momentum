import numpy as np
import pandas as pd
from pathlib import Path
from IPython.display import display
import plotly.graph_objects as go
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pandas.plotting import lag_plot
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import xgboost

# ============================================================
# CHUNK 2: LOAD CSV
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# File paths
# ============================================================


CSV_PATH ="reference/Momentum- Resersch/Book00662577 From 26.3.25 until 26.3.26/minute_full_with_y_adjusted_with_stage_time00662577.csv"
#OUTPUT_DIR = Path("rolling_f1_f2_row_probability_outputs")
#OUTPUT_DIR.mkdir(exist_ok=True)

minute_full_with_y = pd.read_csv(CSV_PATH)

print("Loaded:", CSV_PATH)
print("Shape:", minute_full_with_y.shape)
display(minute_full_with_y.head())
display(pd.DataFrame({"columns": minute_full_with_y.columns}))

# ============================================================
# FILTER minute_full_with_y
# Keep only target_date groups with at least 300 rows
# ============================================================

# Make safe copy
df = minute_full_with_y.copy()

# Make sure target_date is datetime
df["target_date"] = pd.to_datetime(
    df["target_date"],
    errors="coerce"
)

# Make sure time is datetime
df["time"] = pd.to_datetime(
    df["time"],
    errors="coerce"
)

# Make sure Y is numeric
df["Y"] = pd.to_numeric(
    df["Y"],
    errors="coerce"
)

# Remove rows where target_date or Y is missing
df = df.dropna(subset=["target_date", "Y"]).copy()

# Convert Y to int
df["Y"] = df["Y"].astype(int)

# Normalize target_date to date only
df["target_date"] = df["target_date"].dt.normalize()

# Count rows per target_date
target_date_counts = (
    df.groupby("target_date")
    .size()
    .rename("rows_per_target_date")
    .reset_index()
)

# Keep only dates with at least 300 rows
valid_target_dates = target_date_counts.loc[
    target_date_counts["rows_per_target_date"] >= 100,
    "target_date"
]

# Filter dataframe
minute_full_with_y_filtered = df[
    df["target_date"].isin(valid_target_dates)
].copy()


# ============================================================
# CHECK RESULT
# ============================================================

print("Original shape:", minute_full_with_y.shape)
print("Filtered shape:", minute_full_with_y_filtered.shape)
print("Number of valid target_date days:", minute_full_with_y_filtered["target_date"].nunique())

import pandas as pd

df = minute_full_with_y_filtered.copy()

# ============================================================
# CLEAN DATE
# ============================================================

df["target_date"] = pd.to_datetime(
    df["target_date"],
    dayfirst=True,
    errors="coerce"
).dt.date

# Remove bad dates
df = df.dropna(subset=["target_date"]).copy()

dates = sorted(df["target_date"].unique())


#df["target_date"] = pd.to_datetime(df["target_date"]).dt.date

#dates = sorted(df["target_date"].dropna().unique())

# ============================================================
# FIND DATE RANGES
# ============================================================

ranges = []

if len(dates) > 0:
    start = dates[0]
    prev = dates[0]

    for d in dates[1:]:
        if (d - prev).days == 1:
            prev = d
        else:
            ranges.append((start, prev))
            start = d
            prev = d

    ranges.append((start, prev))

# ============================================================
# PRINT RESULT
# ============================================================

print("============================================================")
print("DATE RANGES AND SINGLE DAYS")
print("============================================================")

for start, end in ranges:
    if start == end:
        print(f"Single day: {start}")
    else:
        days_count = (end - start).days + 1
        print(f"Range: {start} -> {end} | {days_count} days")

import pandas as pd

# ============================================================
# DATA
# ============================================================

df = minute_full_with_y_filtered.copy()

# ============================================================
# CLEAN DATE
# ============================================================

df["target_date"] = pd.to_datetime(df["target_date"], errors="coerce").dt.date
df = df.dropna(subset=["target_date"]).copy()

dates = sorted(df["target_date"].unique())

# ============================================================
# FIND DATE RANGES / CHUNKS
# ============================================================

ranges = []

if len(dates) > 0:
    start = dates[0]
    prev = dates[0]

    for d in dates[1:]:
        if (d - prev).days == 1:
            prev = d
        else:
            ranges.append((start, prev))
            start = d
            prev = d

    ranges.append((start, prev))

# ============================================================
# CREATE CHUNKS TABLE
# ============================================================

chunks_df = pd.DataFrame([
    {
        "chunk_id": i,
        "start_date": start,
        "end_date": end,
        "days_count": (end - start).days + 1,
        "type": "single_day" if start == end else "range",
        "rows": len(df[(df["target_date"] >= start) & (df["target_date"] <= end)])
    }
    for i, (start, end) in enumerate(ranges)
])

print("============================================================")
print("DATE CHUNKS")
print("============================================================")

display(chunks_df)

#selected_chunk_ids = [0,1,2,3,4,5,6,7,8,9,10]
#selected_chunk_ids = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30]
selected_chunk_ids = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58]
#selected_chunk_ids = [11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,28,29,30]
# ============================================================
# CONCAT SELECTED CHUNKS INTO NEW DATAFRAME
# ============================================================

selected_ranges = chunks_df[
    chunks_df["chunk_id"].isin(selected_chunk_ids)
].copy()

dfs_to_concat = []

for _, row in selected_ranges.iterrows():
    start_date = row["start_date"]
    end_date = row["end_date"]

    chunk_df = df[
        (df["target_date"] >= start_date) &
        (df["target_date"] <= end_date)
    ].copy()

    chunk_df["source_chunk_id"] = row["chunk_id"]
    chunk_df["source_chunk_start_date"] = start_date
    chunk_df["source_chunk_end_date"] = end_date

    dfs_to_concat.append(chunk_df)

if len(dfs_to_concat) == 0:
    minute_full_with_y_selected_chunks = pd.DataFrame()
    print("No chunks selected.")
else:
    minute_full_with_y_selected_chunks = (
        pd.concat(dfs_to_concat, ignore_index=True)
        .sort_values(["target_date", "created_at"] if "created_at" in df.columns else ["target_date"])
        .reset_index(drop=True)
    )

print("============================================================")
print("SELECTED CHUNKS SUMMARY")
print("============================================================")

print("Selected chunk ids:", selected_chunk_ids)
print("New dataframe rows:", len(minute_full_with_y_selected_chunks))

display(
    minute_full_with_y_selected_chunks
    .groupby("target_date")
    .size()
    .rename("rows")
    .reset_index()
)


# ============================================================
# SIMPLE ROLLING 2H EVENT DETECTION
#
# 1. Learn rolling 2H outlier in volume
# 2. Learn rolling 2H outlier in diff using q01 and q99
# 3. Learn rolling 2H outlier in vwap_slope_1m using q01 and q99
# 4. z_score outlier using fixed thresholds -2 and 2
# 5. Around every volume outlier, look backward/forward 5 min
#    If diff OR z_score OR vwap_slope_1m outlier exists around it -> mark event
#
# IMPORTANT:
# This version ignores stage_dummy_outlier completely.
# dummy_A / dummy_B / dummy_W are NOT used to confirm events.
# ============================================================

import pandas as pd
import numpy as np


# ============================================================
# INPUT
# ============================================================

df = minute_full_with_y_filtered.copy()


# ============================================================
# PARAMETERS
# ============================================================

# ------------------------------------------------------------
# Volume outlier
# ------------------------------------------------------------

VOL_ROLLING_WINDOW = "2H"
VOL_Q_LEVEL = 0.95

# ------------------------------------------------------------
# Diff outlier
# ------------------------------------------------------------

DIFF_ROLLING_WINDOW = "2H"
DIFF_Q_LOW = 0.01
DIFF_Q_HIGH = 0.99

# ------------------------------------------------------------
# VWAP slope outlier
# ------------------------------------------------------------

VWAP_SLOPE_ROLLING_WINDOW = "2H"
VWAP_SLOPE_Q_LOW = 0.01
VWAP_SLOPE_Q_HIGH = 0.99

# ------------------------------------------------------------
# z_score fixed thresholds
# ------------------------------------------------------------

Z_LOW_THRESHOLD = -2
Z_HIGH_THRESHOLD = 2

# ------------------------------------------------------------
# Around every volume outlier
# ------------------------------------------------------------

LOOKBACK_MINUTES = 3
LOOKFORWARD_MINUTES = 3
IGNORE_CURRENT_MINUTE = True


# ============================================================
# CLEAN DATA
# ============================================================

df["time"] = pd.to_datetime(
    df["time"],
    errors="coerce"
)

df["target_date"] = pd.to_datetime(
    df["target_date"],
    errors="coerce"
).dt.normalize()

for col in [
    "qty_sum",
    "price_1m",
    "diff",
    "z_score",
    "vwap_slope_1m",
]:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df = df.dropna(
    subset=[
        "time",
        "target_date",
        "qty_sum",
        "price_1m",
        "diff",
        "z_score",
        "vwap_slope_1m",
    ]
).copy()

df = df.sort_values(
    ["target_date", "time"]
).reset_index(drop=True)


# ============================================================
# FUNCTION:
# ADD SIMPLE SAME-DAY ROLLING 2H THRESHOLDS
# ============================================================

def add_rolling_2h_thresholds_volume_diff_vwap(df):
    """
    Creates rolling 2H threshold columns:

        qty_sum_q95_2h

        diff_q_low_2h
        diff_q_high_2h

        vwap_slope_q_low_2h
        vwap_slope_q_high_2h

    Logic:
        For every day separately:
            threshold at time t is learned only from previous 2 hours.
            rolling(..., closed="left") prevents using the current row.
    """

    df = df.copy()

    df["time"] = pd.to_datetime(
        df["time"],
        errors="coerce"
    )

    df["target_date"] = pd.to_datetime(
        df["target_date"],
        errors="coerce"
    ).dt.normalize()

    df = df.sort_values(
        ["target_date", "time"]
    ).reset_index(drop=True)

    out_list = []

    for target_date, day_df in df.groupby("target_date", sort=True):

        day_df = day_df.copy()
        day_df = day_df.sort_values("time").reset_index(drop=True)

        day_df = day_df.set_index(
            "time",
            drop=False
        ).sort_index()

        # ----------------------------------------------------
        # Volume q95 from previous 2 hours
        # ----------------------------------------------------

        day_df["qty_sum_q95_2h"] = (
            day_df["qty_sum"]
            .rolling(
                VOL_ROLLING_WINDOW,
                closed="left"
            )
            .quantile(VOL_Q_LEVEL)
        )

        # ----------------------------------------------------
        # Diff q01 / q99 from previous 2 hours
        # ----------------------------------------------------

        day_df["diff_q_low_2h"] = (
            day_df["diff"]
            .rolling(
                DIFF_ROLLING_WINDOW,
                closed="left"
            )
            .quantile(DIFF_Q_LOW)
        )

        day_df["diff_q_high_2h"] = (
            day_df["diff"]
            .rolling(
                DIFF_ROLLING_WINDOW,
                closed="left"
            )
            .quantile(DIFF_Q_HIGH)
        )

        # ----------------------------------------------------
        # VWAP slope q01 / q99 from previous 2 hours
        # ----------------------------------------------------

        day_df["vwap_slope_q_low_2h"] = (
            day_df["vwap_slope_1m"]
            .rolling(
                VWAP_SLOPE_ROLLING_WINDOW,
                closed="left"
            )
            .quantile(VWAP_SLOPE_Q_LOW)
        )

        day_df["vwap_slope_q_high_2h"] = (
            day_df["vwap_slope_1m"]
            .rolling(
                VWAP_SLOPE_ROLLING_WINDOW,
                closed="left"
            )
            .quantile(VWAP_SLOPE_Q_HIGH)
        )

        # Source columns for debug
        day_df["volume_threshold_source"] = "rolling_2h"
        day_df["diff_threshold_source"] = "rolling_2h"
        day_df["vwap_slope_threshold_source"] = "rolling_2h"

        day_df = day_df.reset_index(drop=True)

        out_list.append(day_df)

    out = (
        pd.concat(out_list)
        .sort_values(["target_date", "time"])
        .reset_index(drop=True)
    )

    return out


# ============================================================
# ADD ROLLING 2H THRESHOLDS
# ============================================================

df = add_rolling_2h_thresholds_volume_diff_vwap(df)


# ============================================================
# FUNCTION: PROCESS ONE DAY
# ============================================================

def detect_volume_move_events_one_day(day_df):

    day_df = day_df.copy()
    day_df = day_df.sort_values("time").reset_index(drop=True)

    day_df = day_df.set_index(
        "time",
        drop=False
    ).sort_index()

    # ========================================================
    # 1. VOLUME OUTLIER
    # ========================================================

    day_df["vol_outlier"] = (
        day_df["qty_sum"] >= day_df["qty_sum_q95_2h"]
    ).fillna(False)

    # ========================================================
    # 2. DIFF OUTLIER
    # ========================================================

    day_df["diff_outlier_low"] = (
        day_df["diff"] <= day_df["diff_q_low_2h"]
    ).fillna(False)

    day_df["diff_outlier_high"] = (
        day_df["diff"] >= day_df["diff_q_high_2h"]
    ).fillna(False)

    day_df["diff_outlier"] = (
        day_df["diff_outlier_low"] |
        day_df["diff_outlier_high"]
    )

    # ========================================================
    # 3. VWAP SLOPE OUTLIER
    # ========================================================

    day_df["vwap_slope_outlier_low"] = (
        day_df["vwap_slope_1m"] <= day_df["vwap_slope_q_low_2h"]
    ).fillna(False)

    day_df["vwap_slope_outlier_high"] = (
        day_df["vwap_slope_1m"] >= day_df["vwap_slope_q_high_2h"]
    ).fillna(False)

    day_df["vwap_slope_outlier"] = (
        day_df["vwap_slope_outlier_low"] |
        day_df["vwap_slope_outlier_high"]
    )

    # ========================================================
    # 4. Z_SCORE OUTLIER
    # ========================================================

    day_df["z_outlier_low"] = (
        day_df["z_score"] <= Z_LOW_THRESHOLD
    )

    day_df["z_outlier_high"] = (
        day_df["z_score"] >= Z_HIGH_THRESHOLD
    )

    day_df["z_outlier"] = (
        day_df["z_outlier_low"] |
        day_df["z_outlier_high"]
    )

    # ========================================================
    # 5. MOVE OUTLIER
    #
    # IMPORTANT:
    # This version ignores stage_dummy_outlier completely.
    # Only these confirm volume events:
    #     diff_outlier OR z_outlier OR vwap_slope_outlier
    # ========================================================

    day_df["move_outlier"] = (
        day_df["diff_outlier"] |
        day_df["z_outlier"] |
        day_df["vwap_slope_outlier"]
    )

    # Debug: why this row is a move_outlier
    day_df["move_outlier_reason"] = ""

    day_df.loc[
        day_df["diff_outlier"],
        "move_outlier_reason"
    ] += "diff|"

    day_df.loc[
        day_df["z_outlier"],
        "move_outlier_reason"
    ] += "z|"

    day_df.loc[
        day_df["vwap_slope_outlier"],
        "move_outlier_reason"
    ] += "vwap_slope|"

    day_df["move_outlier_reason"] = (
        day_df["move_outlier_reason"]
        .str.rstrip("|")
    )

    # ========================================================
    # 6. EVENT COLUMNS
    # ========================================================

    day_df["event_area"] = False
    day_df["event_volume_point"] = False
    day_df["event_confirm_point"] = False

    day_df["event_id"] = np.nan
    day_df["event_start"] = pd.NaT
    day_df["event_end"] = pd.NaT
    day_df["event_volume_time"] = pd.NaT
    day_df["event_confirm_time"] = pd.NaT
    day_df["event_distance_minutes"] = np.nan
    day_df["event_relation"] = None

    event_id = 0

    volume_times = day_df.loc[
        day_df["vol_outlier"],
        "time"
    ].tolist()

    # ========================================================
    # 7. FOR EACH VOLUME OUTLIER, LOOK BACKWARD/FORWARD 5 MIN
    # ========================================================

    for volume_time in volume_times:

        if IGNORE_CURRENT_MINUTE:

            backward_start = (
                volume_time -
                pd.Timedelta(minutes=LOOKBACK_MINUTES)
            )

            backward_end = (
                volume_time -
                pd.Timedelta(minutes=1)
            )

            forward_start = (
                volume_time +
                pd.Timedelta(minutes=1)
            )

            forward_end = (
                volume_time +
                pd.Timedelta(minutes=LOOKFORWARD_MINUTES)
            )

        else:

            backward_start = (
                volume_time -
                pd.Timedelta(minutes=LOOKBACK_MINUTES)
            )

            backward_end = volume_time

            forward_start = volume_time

            forward_end = (
                volume_time +
                pd.Timedelta(minutes=LOOKFORWARD_MINUTES)
            )

        backward_df = day_df[
            (day_df["time"] >= backward_start) &
            (day_df["time"] <= backward_end)
        ].copy()

        backward_confirm_df = backward_df[
            backward_df["move_outlier"]
        ].copy()

        forward_df = day_df[
            (day_df["time"] >= forward_start) &
            (day_df["time"] <= forward_end)
        ].copy()

        forward_confirm_df = forward_df[
            forward_df["move_outlier"]
        ].copy()

        candidates = []

        if not backward_confirm_df.empty:

            backward_row = backward_confirm_df.iloc[-1]
            backward_confirm_time = backward_row["time"]

            candidates.append({
                "confirm_time": backward_confirm_time,
                "event_relation": "move_before_volume",
                "distance_minutes": (
                    volume_time - backward_confirm_time
                ).total_seconds() / 60,
            })

        if not forward_confirm_df.empty:

            forward_row = forward_confirm_df.iloc[0]
            forward_confirm_time = forward_row["time"]

            candidates.append({
                "confirm_time": forward_confirm_time,
                "event_relation": "move_after_volume",
                "distance_minutes": (
                    forward_confirm_time - volume_time
                ).total_seconds() / 60,
            })

        if len(candidates) == 0:
            continue

        best_candidate = sorted(
            candidates,
            key=lambda x: x["distance_minutes"]
        )[0]

        confirm_time = best_candidate["confirm_time"]
        event_relation = best_candidate["event_relation"]
        distance_minutes = best_candidate["distance_minutes"]

        event_start = min(volume_time, confirm_time)
        event_end = max(volume_time, confirm_time)

        area_mask = (
            (day_df["time"] >= event_start) &
            (day_df["time"] <= event_end)
        )

        event_id += 1

        day_df.loc[area_mask, "event_area"] = True
        day_df.loc[area_mask, "event_id"] = event_id
        day_df.loc[area_mask, "event_start"] = event_start
        day_df.loc[area_mask, "event_end"] = event_end
        day_df.loc[area_mask, "event_volume_time"] = volume_time
        day_df.loc[area_mask, "event_confirm_time"] = confirm_time
        day_df.loc[area_mask, "event_distance_minutes"] = distance_minutes
        day_df.loc[area_mask, "event_relation"] = event_relation

        day_df.loc[
            day_df["time"] == volume_time,
            "event_volume_point"
        ] = True

        day_df.loc[
            day_df["time"] == confirm_time,
            "event_confirm_point"
        ] = True

    day_df = day_df.reset_index(drop=True)

    return day_df


# ============================================================
# RUN FOR ALL TARGET DATES
# ============================================================

result_list = []

target_dates = sorted(
    df["target_date"]
    .dropna()
    .unique()
)

print("=" * 100)
print("RUN SIMPLE ROLLING 2H VOLUME + DIFF + VWAP EVENT DETECTION")
print("=" * 100)
print("Dates:", len(target_dates))

print("\nVolume threshold:")
print("  rolling 2H q95, closed='left'")

print("\nDiff threshold:")
print("  rolling 2H q01/q99, closed='left'")

print("\nVWAP slope threshold:")
print("  rolling 2H q01/q99, closed='left'")

print("\nZ low threshold:", Z_LOW_THRESHOLD)
print("Z high threshold:", Z_HIGH_THRESHOLD)
print("Look backward:", LOOKBACK_MINUTES, "minutes")
print("Look forward:", LOOKFORWARD_MINUTES, "minutes")
print("Ignore current minute:", IGNORE_CURRENT_MINUTE)
print("Stage dummy outlier: ignored completely")

for target_date in target_dates:

    day_df = df[
        df["target_date"] == target_date
    ].copy()

    print("-" * 100)
    print(
        "Processing:",
        pd.Timestamp(target_date).date(),
        "| rows:",
        len(day_df)
    )

    day_result = detect_volume_move_events_one_day(day_df)

    print("Volume outliers:", int(day_result["vol_outlier"].sum()))
    print("Diff outliers:", int(day_result["diff_outlier"].sum()))
    print("Z outliers:", int(day_result["z_outlier"].sum()))
    print("VWAP slope outliers:", int(day_result["vwap_slope_outlier"].sum()))
    print("Move outliers:", int(day_result["move_outlier"].sum()))
    print("Events:", int(day_result["event_id"].nunique(dropna=True)))

    result_list.append(day_result)


event_result_df = (
    pd.concat(result_list)
    .sort_values(["target_date", "time"])
    .reset_index(drop=True)
)


# ============================================================
# OUTPUT DATAFRAMES
# ============================================================

event_area_df = event_result_df[
    event_result_df["event_area"]
].copy()

event_volume_points_df = event_result_df[
    event_result_df["event_volume_point"]
].copy()

event_confirm_points_df = event_result_df[
    event_result_df["event_confirm_point"]
].copy()


# ============================================================
# EVENT SUMMARY
# One row per event
# IMPORTANT:
# group by target_date + event_id because event_id restarts every day.
# ============================================================

if event_area_df.empty:

    event_summary_df = pd.DataFrame()

else:

    event_summary_df = (
        event_area_df
        .dropna(subset=["event_id"])
        .groupby(["target_date", "event_id"], as_index=False)
        .agg(
            event_start=("event_start", "first"),
            event_end=("event_end", "first"),
            event_volume_time=("event_volume_time", "first"),
            event_confirm_time=("event_confirm_time", "first"),
            event_distance_minutes=("event_distance_minutes", "first"),
            event_relation=("event_relation", "first"),
            rows_in_area=("time", "size"),

            start_price=("price_1m", "first"),
            end_price=("price_1m", "last"),
            max_price=("price_1m", "max"),
            min_price=("price_1m", "min"),

            max_qty_sum=("qty_sum", "max"),
            max_qty_q95=("qty_sum_q95_2h", "max"),

            max_diff=("diff", "max"),
            min_diff=("diff", "min"),
            max_diff_q_high=("diff_q_high_2h", "max"),
            min_diff_q_low=("diff_q_low_2h", "min"),

            max_vwap_slope=("vwap_slope_1m", "max"),
            min_vwap_slope=("vwap_slope_1m", "min"),
            max_vwap_slope_q_high=("vwap_slope_q_high_2h", "max"),
            min_vwap_slope_q_low=("vwap_slope_q_low_2h", "min"),

            max_z_score=("z_score", "max"),
            min_z_score=("z_score", "min"),

            volume_points=("event_volume_point", "sum"),
            confirm_points=("event_confirm_point", "sum"),

            volume_threshold_source=("volume_threshold_source", "first"),
            diff_threshold_source=("diff_threshold_source", "first"),
            vwap_slope_threshold_source=("vwap_slope_threshold_source", "first"),
        )
    )

    event_summary_df["price_change_pct"] = (
        event_summary_df["end_price"] /
        event_summary_df["start_price"] - 1
    ) * 100


# ============================================================
# ADD Y_hat TO event_result_df
# ============================================================

event_result_df["Y"] = pd.to_numeric(
    event_result_df["Y"],
    errors="coerce"
)

event_result_df["Y_hat"] = event_result_df["Y"].map({
    -2: -2,
    -1: 0,
     0: 0,
     1: 0,
     2: 2,
})

event_result_df["Y_hat"] = (
    event_result_df["Y_hat"]
    .fillna(0)
    .astype(int)
)


# ============================================================
# DISPLAY SUMMARY
# ============================================================

print("\n" + "=" * 100)
print("FINAL SUMMARY")
print("=" * 100)

print("All rows:", len(event_result_df))
print("Rows inside event areas:", len(event_area_df))
print("Volume points:", len(event_volume_points_df))
print("Confirm points:", len(event_confirm_points_df))
print("Events:", len(event_summary_df))

if not event_summary_df.empty:

    print("\nEvent relation distribution:")
    display(
        event_summary_df["event_relation"]
        .value_counts(dropna=False)
        .rename_axis("event_relation")
        .reset_index(name="count")
    )

    print("\nEvent volume threshold source distribution:")
    display(
        event_summary_df["volume_threshold_source"]
        .value_counts(dropna=False)
        .rename_axis("volume_threshold_source")
        .reset_index(name="events")
    )

    print("\nEvent diff threshold source distribution:")
    display(
        event_summary_df["diff_threshold_source"]
        .value_counts(dropna=False)
        .rename_axis("diff_threshold_source")
        .reset_index(name="events")
    )

    print("\nEvent vwap_slope threshold source distribution:")
    display(
        event_summary_df["vwap_slope_threshold_source"]
        .value_counts(dropna=False)
        .rename_axis("vwap_slope_threshold_source")
        .reset_index(name="events")
    )

print("\nSummary by date:")

summary_by_date = (
    event_result_df
    .groupby("target_date")
    .agg(
        rows=("time", "size"),

        volume_rolling_2h_rows=(
            "volume_threshold_source",
            lambda x: (x == "rolling_2h").sum()
        ),

        diff_rolling_2h_rows=(
            "diff_threshold_source",
            lambda x: (x == "rolling_2h").sum()
        ),

        vwap_rolling_2h_rows=(
            "vwap_slope_threshold_source",
            lambda x: (x == "rolling_2h").sum()
        ),

        vol_outliers=("vol_outlier", "sum"),

        diff_outliers=("diff_outlier", "sum"),
        diff_low_outliers=("diff_outlier_low", "sum"),
        diff_high_outliers=("diff_outlier_high", "sum"),

        z_outliers=("z_outlier", "sum"),
        z_low_outliers=("z_outlier_low", "sum"),
        z_high_outliers=("z_outlier_high", "sum"),

        vwap_slope_outliers=("vwap_slope_outlier", "sum"),
        vwap_slope_low_outliers=("vwap_slope_outlier_low", "sum"),
        vwap_slope_high_outliers=("vwap_slope_outlier_high", "sum"),

        move_outliers=("move_outlier", "sum"),

        event_rows=("event_area", "sum"),
        volume_points=("event_volume_point", "sum"),
        confirm_points=("event_confirm_point", "sum"),
        events=("event_id", lambda x: x.nunique(dropna=True)),
    )
    .reset_index()
)

display(summary_by_date)

print("\nEvent summary:")
display(event_summary_df.head(100))


# ============================================================
# OPTIONAL CLEANUP
# ============================================================

try:
    del day_df
except Exception:
    pass

try:
    del day_result
except Exception:
    pass

try:
    del result_list
except Exception:
    pass

try:
    del df
except Exception:
    pass


# ============================================================
# OPTIONAL SAVE
# ============================================================

# event_result_df.to_csv("rolling_2h_event_result_all_rows_no_stage_dummy.csv", index=False)
# event_area_df.to_csv("rolling_2h_event_area_rows_no_stage_dummy.csv", index=False)
# event_summary_df.to_csv("rolling_2h_event_summary_no_stage_dummy.csv", index=False)
# summary_by_date.to_csv("rolling_2h_summary_by_date_no_stage_dummy.csv", index=False)



import numpy as np
import pandas as pd


# ============================================================
# CREATE AGGREGATED EVENT DATAFRAME
# Based on event_area_df
# Group by target_date + event_id
# ============================================================

df_events = event_area_df.copy()
minutes = 2


# ============================================================
# CLEAN COLUMNS
# ============================================================

df_events["target_date"] = pd.to_datetime(
    df_events["target_date"],
    errors="coerce"
).dt.normalize()

df_events["event_id"] = pd.to_numeric(
    df_events["event_id"],
    errors="coerce"
)

df_events = df_events.dropna(
    subset=["target_date", "event_id"]
).copy()


# ============================================================
# CLEAN STAGE TIME + DUMMY COLUMNS
# ============================================================
# Important:
# Stage_time_A / Stage_time_B / Stage_time_W are minute-level seconds.
# In event_agg_df we sum them over all minute rows inside the event area.
#
# Example:
# event has 3 rows:
#     maximum A+B+W time can be up to 3 * 60 = 180 seconds.
# ============================================================

stage_time_cols = [
    "Stage_time_A",
    "Stage_time_B",
    "Stage_time_W",
]

dummy_cols = [
    "dummy_A",
    "dummy_B",
    "dummy_W",
]

# Create missing stage-time columns as 0 so the code will not crash
for col in stage_time_cols:
    if col not in df_events.columns:
        print(f"Warning: {col} not found in event_area_df. Creating it as 0.")
        df_events[col] = 0.0

    df_events[col] = pd.to_numeric(
        df_events[col],
        errors="coerce"
    ).fillna(0.0)

# Create missing dummy columns as 0 so the code will not crash
for col in dummy_cols:
    if col not in df_events.columns:
        print(f"Warning: {col} not found in event_area_df. Creating it as 0.")
        df_events[col] = 0

    df_events[col] = pd.to_numeric(
        df_events[col],
        errors="coerce"
    ).fillna(0).astype(int)


# Optional: if stage_dummy_outlier exists from your previous detection code,
# clean it too.
if "stage_dummy_outlier" in df_events.columns:
    df_events["stage_dummy_outlier"] = (
        df_events["stage_dummy_outlier"]
        .fillna(False)
        .astype(bool)
    )


# ============================================================
# FIND DEAL COUNT COLUMN
# ============================================================

if "deals_count" in df_events.columns:
    DEAL_COUNT_COL = "deals_count"
elif "deal_count" in df_events.columns:
    DEAL_COUNT_COL = "deal_count"
else:
    DEAL_COUNT_COL = None
    print("Warning: no deals_count / deal_count column found")


# ============================================================
# BOOLEAN OR AGGREGATION
# True if at least one row inside the event has True / 1
# ============================================================

def bool_or(x):
    return bool(
        x.fillna(False)
         .astype(bool)
         .any()
    )


def dummy_or_int(x):
    return int(
        pd.to_numeric(x, errors="coerce")
        .fillna(0)
        .astype(int)
        .gt(0)
        .any()
    )


# ============================================================
# Y AGGREGATION
# ============================================================

def aggregate_y(y_series):
    """
    Logic:
    1. If event area has both -2 and 2 => conflict, return 99
    2. If event area has at least one -2 => return -2
    3. If event area has at least one 2 => return 2
    4. Otherwise return mode(Y)
    """

    y = pd.to_numeric(y_series, errors="coerce").dropna()

    if y.empty:
        return np.nan

    y_values = set(y.astype(int).tolist())

    if (-2 in y_values) and (2 in y_values):
        return 99

    if -2 in y_values:
        return -2

    if 2 in y_values:
        return 2

    mode_values = y.mode()

    if mode_values.empty:
        return np.nan

    return mode_values.iloc[0]


# ============================================================
# AGGREGATION DICTIONARY
# ============================================================

agg_dict = {
    # --------------------------------------------------------
    # Event time info
    # --------------------------------------------------------
    "event_start": ("event_start", "first"),
    "event_end": ("event_end", "first"),
    "event_volume_time": ("event_volume_time", "first"),
    "event_confirm_time": ("event_confirm_time", "first"),
    "event_distance_minutes": ("event_distance_minutes", "first"),
    "event_relation": ("event_relation", "first"),

    # --------------------------------------------------------
    # Rows inside event
    # --------------------------------------------------------
    "rows_in_event_area": ("time", "size"),

    # --------------------------------------------------------
    # Price min / max
    # --------------------------------------------------------
    "price_min": ("price_1m", "min"),
    "price_max": ("price_1m", "max"),

    # --------------------------------------------------------
    # qty_sum min / max
    # --------------------------------------------------------
    "qty_sum_min": ("qty_sum", "min"),
    "qty_sum_max": ("qty_sum", "max"),

    # --------------------------------------------------------
    # Volume outlier OR
    # --------------------------------------------------------
    "vol_outlier_or": ("vol_outlier", bool_or),

    # --------------------------------------------------------
    # Diff min / max + outlier OR flags
    # --------------------------------------------------------
    "diff_min": ("diff", "min"),
    "diff_max": ("diff", "max"),

    "diff_outlier_low_or": ("diff_outlier_low", bool_or),
    "diff_outlier_high_or": ("diff_outlier_high", bool_or),
    "diff_outlier_or": ("diff_outlier", bool_or),

    # --------------------------------------------------------
    # VWAP slope min / max + outlier OR flags
    # --------------------------------------------------------
    "vwap_slope_min": ("vwap_slope_1m", "min"),
    "vwap_slope_max": ("vwap_slope_1m", "max"),

    "vwap_slope_outlier_low_or": ("vwap_slope_outlier_low", bool_or),
    "vwap_slope_outlier_high_or": ("vwap_slope_outlier_high", bool_or),
    "vwap_slope_outlier_or": ("vwap_slope_outlier", bool_or),

    # --------------------------------------------------------
    # z_score min / max + outlier OR flags
    # --------------------------------------------------------
    "z_score_min": ("z_score", "min"),
    "z_score_max": ("z_score", "max"),

    "z_outlier_low_or": ("z_outlier_low", bool_or),
    "z_outlier_high_or": ("z_outlier_high", bool_or),
    "z_outlier_or": ("z_outlier", bool_or),

    # --------------------------------------------------------
    # General move outlier OR
    # --------------------------------------------------------
    "move_outlier_or": ("move_outlier", bool_or),

    # --------------------------------------------------------
    # NEW: Stage time aggregation
    # Sum seconds inside the full event area
    # --------------------------------------------------------
    "Stage_time_A": ("Stage_time_A", "sum"),
    "Stage_time_B": ("Stage_time_B", "sum"),
    "Stage_time_W": ("Stage_time_W", "sum"),

    # --------------------------------------------------------
    # NEW: Stage dummy aggregation
    # 1 if at least one minute inside event area has the dummy active
    # --------------------------------------------------------
    "dummy_A": ("dummy_A", dummy_or_int),
    "dummy_B": ("dummy_B", dummy_or_int),
    "dummy_W": ("dummy_W", dummy_or_int),

    # --------------------------------------------------------
    # Aggregated Y
    # --------------------------------------------------------
    "Y_agg": ("Y", aggregate_y),
}


# ============================================================
# OPTIONAL STAGE COLUMNS IF THEY EXIST
# ============================================================

if "stage_dummy_outlier" in df_events.columns:
    agg_dict["stage_dummy_outlier_or"] = ("stage_dummy_outlier", bool_or)

if "stage_dummy_signal" in df_events.columns:
    agg_dict["stage_dummy_signal_first"] = ("stage_dummy_signal", "first")

if "move_outlier_reason" in df_events.columns:
    agg_dict["move_outlier_reason_first"] = ("move_outlier_reason", "first")


# ============================================================
# ADD DEAL COUNT MIN / MAX ONLY IF COLUMN EXISTS
# ============================================================

if DEAL_COUNT_COL is not None:
    agg_dict["deal_count_min"] = (DEAL_COUNT_COL, "min")
    agg_dict["deal_count_max"] = (DEAL_COUNT_COL, "max")


# ============================================================
# CREATE FINAL EVENT AGGREGATED DATAFRAME
# ============================================================

event_agg_df = (
    df_events
    .groupby(["target_date", "event_id"], as_index=False)
    .agg(**agg_dict)
)


# Make sure dummy columns are 0/1 integers
for col in ["dummy_A", "dummy_B", "dummy_W"]:
    event_agg_df[col] = (
        pd.to_numeric(event_agg_df[col], errors="coerce")
        .fillna(0)
        .astype(int)
    )


# Make sure stage-time columns are numeric seconds
for col in ["Stage_time_A", "Stage_time_B", "Stage_time_W"]:
    event_agg_df[col] = pd.to_numeric(
        event_agg_df[col],
        errors="coerce"
    ).fillna(0.0)


# ============================================================
# EXTRA STAGE FEATURES
# ============================================================

event_agg_df["Stage_has_any_dummy"] = (
    (event_agg_df["dummy_A"] == 1) |
    (event_agg_df["dummy_B"] == 1) |
    (event_agg_df["dummy_W"] == 1)
).astype(int)

event_agg_df["Stage_dummy_count"] = (
    event_agg_df["dummy_A"] +
    event_agg_df["dummy_B"] +
    event_agg_df["dummy_W"]
)

# Maximum possible time in all rows of event area:
# rows_in_event_area * 60 seconds.
event_agg_df["event_area_max_seconds"] = (
    event_agg_df["rows_in_event_area"] * 60
)

event_agg_df["Stage_time_A_share_of_event"] = np.where(
    event_agg_df["event_area_max_seconds"] > 0,
    event_agg_df["Stage_time_A"] / event_agg_df["event_area_max_seconds"],
    np.nan
)

event_agg_df["Stage_time_B_share_of_event"] = np.where(
    event_agg_df["event_area_max_seconds"] > 0,
    event_agg_df["Stage_time_B"] / event_agg_df["event_area_max_seconds"],
    np.nan
)

event_agg_df["Stage_time_W_share_of_event"] = np.where(
    event_agg_df["event_area_max_seconds"] > 0,
    event_agg_df["Stage_time_W"] / event_agg_df["event_area_max_seconds"],
    np.nan
)


# ============================================================
# SANITY CHECK:
# Per event, A+B+W should not exceed rows_in_event_area * 60 seconds.
# It can be less because N is ignored.
# ============================================================

stage_time_total_abw_for_check = (
    event_agg_df["Stage_time_A"] +
    event_agg_df["Stage_time_B"] +
    event_agg_df["Stage_time_W"]
)

bad_stage_time_mask = (
    stage_time_total_abw_for_check >
    event_agg_df["event_area_max_seconds"] + 1e-9
)

bad_stage_time_count = int(bad_stage_time_mask.sum())

print("Bad stage-time events where A+B+W > rows_in_event_area*60:", bad_stage_time_count)

if bad_stage_time_count > 0:
    display(
        event_agg_df.loc[
            bad_stage_time_mask,
            [
                "target_date",
                "event_id",
                "rows_in_event_area",
                "event_area_max_seconds",
                "Stage_time_A",
                "Stage_time_B",
                "Stage_time_W",
            ]
        ].head(20)
    )


# ============================================================
# FILTER EVENTS: KEEP ONLY EVENTS STARTING FROM 12:00 EACH DAY
# Uncomment if needed
# ============================================================

# event_agg_df["event_start"] = pd.to_datetime(
#     event_agg_df["event_start"],
#     errors="coerce"
# )
#
# event_agg_df = event_agg_df[
#     event_agg_df["event_start"].dt.time >= pd.to_datetime("12:00").time()
# ].copy()
#
# event_agg_df = event_agg_df.reset_index(drop=True)
#
# print("Events after 12:00 filter:", len(event_agg_df))


# ============================================================
# EXTRA USEFUL COLUMNS
# ============================================================

event_agg_df["price_range"] = (
    event_agg_df["price_max"] -
    event_agg_df["price_min"]
)

event_agg_df["qty_sum_range"] = (
    event_agg_df["qty_sum_max"] -
    event_agg_df["qty_sum_min"]
)

event_agg_df["diff_range"] = (
    event_agg_df["diff_max"] -
    event_agg_df["diff_min"]
)

event_agg_df["vwap_slope_range"] = (
    event_agg_df["vwap_slope_max"] -
    event_agg_df["vwap_slope_min"]
)

event_agg_df["z_score_range"] = (
    event_agg_df["z_score_max"] -
    event_agg_df["z_score_min"]
)


# ============================================================
# CREATE CLEAN OUTLIER VALUE COLUMNS
# If the event has the relevant outlier flag,
# keep the matching min/max value.
# Otherwise put NaN.
# ============================================================

event_agg_df["diff1"] = np.where(
    event_agg_df["diff_outlier_low_or"],
    event_agg_df["diff_min"],
    np.nan
)

event_agg_df["diff99"] = np.where(
    event_agg_df["diff_outlier_high_or"],
    event_agg_df["diff_max"],
    np.nan
)

event_agg_df["vwap_slope1"] = np.where(
    event_agg_df["vwap_slope_outlier_low_or"],
    event_agg_df["vwap_slope_min"],
    np.nan
)

event_agg_df["vwap_slope99"] = np.where(
    event_agg_df["vwap_slope_outlier_high_or"],
    event_agg_df["vwap_slope_max"],
    np.nan
)

event_agg_df["z_score_L"] = np.where(
    event_agg_df["z_outlier_low_or"],
    event_agg_df["z_score_min"],
    np.nan
)

event_agg_df["z_score_H"] = np.where(
    event_agg_df["z_outlier_high_or"],
    event_agg_df["z_score_max"],
    np.nan
)


# ============================================================
# CREATE Y_hat
# ============================================================

event_agg_df["Y_hat"] = event_agg_df["Y_agg"].map({
    -2: -2,
    -1: 0,
     0: 0,
     1: 0,
     2: 2,
     99: 99,
})


# ============================================================
# MOVE IMPORTANT COLUMNS TO END
# ============================================================

cols_to_move_to_end = [
    # Stage event-level features
    "Stage_time_A",
    "Stage_time_B",
    "Stage_time_W",
    "Stage_time_A_share_of_event",
    "Stage_time_B_share_of_event",
    "Stage_time_W_share_of_event",
    "dummy_A",
    "dummy_B",
    "dummy_W",
    "Stage_has_any_dummy",
    "Stage_dummy_count",
    "stage_dummy_outlier_or",
    "stage_dummy_signal_first",
    "move_outlier_reason_first",

    # Clean outlier values
    "diff1",
    "diff99",
    "vwap_slope1",
    "vwap_slope99",
    "z_score_L",
    "z_score_H",

    # Target
    "Y_agg",
    "Y_hat",
]

cols_to_move_to_end = [
    col for col in cols_to_move_to_end
    if col in event_agg_df.columns
]

other_cols = [
    col for col in event_agg_df.columns
    if col not in cols_to_move_to_end
]

event_agg_df = event_agg_df[
    other_cols + cols_to_move_to_end
].copy()


# ============================================================
# DISPLAY EVENT AGG RESULT BEFORE PRICE FEATURES
# ============================================================

print("Aggregated events:", len(event_agg_df))

print("\nStage dummy distribution in event_agg_df:")
display(
    event_agg_df[
        [
            "dummy_A",
            "dummy_B",
            "dummy_W",
            "Stage_has_any_dummy",
            "Stage_dummy_count",
        ]
    ].sum().rename("count").reset_index()
)

print("\nStage time summary in event_agg_df:")
display(
    event_agg_df[
        [
            "Stage_time_A",
            "Stage_time_B",
            "Stage_time_W",
            "Stage_time_A_share_of_event",
            "Stage_time_B_share_of_event",
            "Stage_time_W_share_of_event",
        ]
    ].describe().T
)

display(event_agg_df.head(100))


# ============================================================
# ADD P_t, P_t+2, P_t-2 PRICE FEATURES TO event_agg_df
# Source prices come from event_result_df["price_1m"]
# Time anchor = event_confirm_time
# ============================================================

minute_df = event_result_df.copy()
event_df = event_agg_df.copy()


# ============================================================
# CLEAN minute_df
# ============================================================

minute_df["time"] = pd.to_datetime(
    minute_df["time"],
    errors="coerce"
)

minute_df["target_date"] = pd.to_datetime(
    minute_df["target_date"],
    errors="coerce"
).dt.normalize()

minute_df["price_1m"] = pd.to_numeric(
    minute_df["price_1m"],
    errors="coerce"
)

minute_df = minute_df.dropna(
    subset=["time", "target_date", "price_1m"]
).copy()

minute_df = minute_df.sort_values(
    ["target_date", "time"]
).reset_index(drop=True)


# ============================================================
# CLEAN event_df
# ============================================================

event_df["target_date"] = pd.to_datetime(
    event_df["target_date"],
    errors="coerce"
).dt.normalize()

event_df["event_id"] = pd.to_numeric(
    event_df["event_id"],
    errors="coerce"
)

event_df["event_confirm_time"] = pd.to_datetime(
    event_df["event_confirm_time"],
    errors="coerce"
)

event_df = event_df.dropna(
    subset=["target_date", "event_id", "event_confirm_time"]
).copy()

event_df = event_df.sort_values(
    ["target_date", "event_confirm_time", "event_id"]
).reset_index(drop=True)


# ============================================================
# CREATE REQUESTED TIMES
# ============================================================

event_df["p_t_requested_time"] = event_df["event_confirm_time"]

event_df["p_t_plus_2_requested_time"] = (
    event_df["event_confirm_time"] + pd.Timedelta(minutes=minutes)
)

event_df["p_t_minus_2_requested_time"] = (
    event_df["event_confirm_time"] - pd.Timedelta(minutes=minutes)
)


# ============================================================
# HELPER FUNCTION:
# MERGE PRICE FROM minute_df BY TIME
#
# This version is grouped by target_date to avoid merge_asof sorting issues.
# ============================================================

def add_price_by_time(
    event_df,
    minute_df,
    requested_time_col,
    output_price_col,
    output_actual_time_col,
    direction="nearest",
):
    """
    Adds price_1m from minute_df into event_df by matching requested_time_col.

    direction options:
        nearest  = closest available minute
        forward  = first available minute at or after requested time
        backward = last available minute at or before requested time
    """

    out_parts = []

    for target_date, left_g in event_df.groupby("target_date", sort=True):

        left_g = left_g.copy().sort_values(
            requested_time_col
        ).reset_index(drop=True)

        right_g = minute_df[
            minute_df["target_date"] == target_date
        ][["time", "price_1m"]].copy()

        right_g = right_g.sort_values(
            "time"
        ).reset_index(drop=True)

        if right_g.empty:
            left_g[output_price_col] = np.nan
            left_g[output_actual_time_col] = pd.NaT
            out_parts.append(left_g)
            continue

        merged_g = pd.merge_asof(
            left_g,
            right_g,
            left_on=requested_time_col,
            right_on="time",
            direction=direction,
            tolerance=pd.Timedelta(minutes=1)
        )

        merged_g = merged_g.rename(columns={
            "price_1m": output_price_col,
            "time": output_actual_time_col,
        })

        out_parts.append(merged_g)

    if not out_parts:
        return event_df.copy()

    out = (
        pd.concat(out_parts, ignore_index=True)
        .sort_values(["target_date", "event_confirm_time", "event_id"])
        .reset_index(drop=True)
    )

    return out


# ============================================================
# ADD P_t
# Price at event_confirm_time
# ============================================================

event_df = add_price_by_time(
    event_df=event_df,
    minute_df=minute_df,
    requested_time_col="p_t_requested_time",
    output_price_col="p_t_price_1m",
    output_actual_time_col="p_t_actual_time",
    direction="nearest",
)


# ============================================================
# ADD P_t+2
# Price at event_confirm_time + 2 minutes
# ============================================================

event_df = add_price_by_time(
    event_df=event_df,
    minute_df=minute_df,
    requested_time_col="p_t_plus_2_requested_time",
    output_price_col="p_t_plus_2_price_1m",
    output_actual_time_col="p_t_plus_2_actual_time",
    direction="nearest",
)


# ============================================================
# ADD P_t-2
# Price at event_confirm_time - 2 minutes
# ============================================================

event_df = add_price_by_time(
    event_df=event_df,
    minute_df=minute_df,
    requested_time_col="p_t_minus_2_requested_time",
    output_price_col="p_t_minus_2_price_1m",
    output_actual_time_col="p_t_minus_2_actual_time",
    direction="nearest",
)


# ============================================================
# CALCULATE PERCENTAGE CHANGES
# ============================================================

event_df["pct_change_p_t_plus_2_vs_p_t"] = np.where(
    event_df["p_t_price_1m"].notna() &
    event_df["p_t_plus_2_price_1m"].notna() &
    (event_df["p_t_price_1m"] != 0),
    (event_df["p_t_plus_2_price_1m"] / event_df["p_t_price_1m"] - 1) * 100,
    np.nan
)

event_df["pct_change_p_t_plus_2_vs_p_t_minus_2"] = np.where(
    event_df["p_t_minus_2_price_1m"].notna() &
    event_df["p_t_plus_2_price_1m"].notna() &
    (event_df["p_t_minus_2_price_1m"] != 0),
    (event_df["p_t_plus_2_price_1m"] / event_df["p_t_minus_2_price_1m"] - 1) * 100,
    np.nan
)

event_df["pct_change_p_t_vs_p_t_minus_2"] = np.where(
    event_df["p_t_minus_2_price_1m"].notna() &
    event_df["p_t_price_1m"].notna() &
    (event_df["p_t_minus_2_price_1m"] != 0),
    (event_df["p_t_price_1m"] / event_df["p_t_minus_2_price_1m"] - 1) * 100,
    np.nan
)


# ============================================================
# MOVE NEW PRICE COLUMNS NEAR THE END
# ============================================================

new_price_cols = [
    "p_t_requested_time",
    "p_t_actual_time",
    "p_t_price_1m",

    "p_t_plus_2_requested_time",
    "p_t_plus_2_actual_time",
    "p_t_plus_2_price_1m",

    "p_t_minus_2_requested_time",
    "p_t_minus_2_actual_time",
    "p_t_minus_2_price_1m",

    "pct_change_p_t_plus_2_vs_p_t",
    "pct_change_p_t_vs_p_t_minus_2",
    "pct_change_p_t_plus_2_vs_p_t_minus_2",
]

new_price_cols = [
    col for col in new_price_cols
    if col in event_df.columns
]

other_cols = [
    col for col in event_df.columns
    if col not in new_price_cols
]

event_agg_df = event_df[
    other_cols + new_price_cols
].copy()


# ============================================================
# FINAL DISPLAY
# ============================================================

print("\nFinal event_agg_df shape:", event_agg_df.shape)

print("\nFinal event_agg_df stage columns:")
display(
    event_agg_df[
        [
            "target_date",
            "event_id",
            "rows_in_event_area",
            "Stage_time_A",
            "Stage_time_B",
            "Stage_time_W",
            "dummy_A",
            "dummy_B",
            "dummy_W",
            "Stage_has_any_dummy",
            "Stage_dummy_count",
            "Y_agg",
            "Y_hat",
        ]
    ].head(100)
)

display(event_agg_df.head(100))
event_agg_df.to_csv('reference/Momentum-Production/outliers00662577.csv', index=False)


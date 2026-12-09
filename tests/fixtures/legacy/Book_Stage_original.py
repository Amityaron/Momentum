#Libaeries
#!pip install
#from google.colab import drive
#drive.mount('/content/drive') 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import numpy as np
from scipy import stats
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from datetime import time
# ============================================================
# UPLOAD BOOK ORDER
# ============================================================

file_path = "reference/Air interval/Air interavl bid - ask filter/Book1175934 From 26.3.25 until 26.3.26/Book1175934.csv"
df_Book1094044 = pd.read_csv( file_path)


# ============================================================
# FILTER TRADING PHASE / STATUS
# ============================================================

df_Book1094044 = df_Book1094044[
    (df_Book1094044["trading_phase"] == "T")
    &
    (df_Book1094044["security_status"] == "A")
].copy()


# ============================================================
# CONVERT created_at TO DATETIME
# ============================================================

df_Book1094044["created_at"] = pd.to_datetime(
    df_Book1094044["created_at"],
    errors="coerce"
)


# ============================================================
# FILTER TIME > 10:10
# ============================================================

df_Book1094044 = df_Book1094044[
    df_Book1094044["created_at"].dt.time > time(10, 10)
].copy()


df_Book1094044 = df_Book1094044.reset_index(
    drop=True
)

# ============================================================
# CALCULATE V_ASK / V_BID
# ============================================================

levels = [
    1,
    2,
    3,
    4,
    5
]
for i in levels:

    df_Book1094044[
        f"V_ask_{i}"
    ] = (
        df_Book1094044[
            f"ask_price_{i}"
        ]
        *
        df_Book1094044[
            f"ask_quantity_{i}"
        ]
    ) / 100


    df_Book1094044[
        f"V_bid_{i}"
    ] = (
        df_Book1094044[
            f"bid_price_{i}"
        ]
        *
        df_Book1094044[
            f"bid_quantity_{i}"
        ]
    ) / 100

# ============================================================
# function f_bid and f_ask
# ============================================================

def f_bid(row, money):
    #Input Book.iloc[],money in shekel
    money=money*100
    total_value = 0.0
    total_qty = 0.0

    levels = [1, 2, 3, 4, 5]
    
    for i in levels:
        price = float(row[f"bid_price_{i}"])
        qty   = float(row[f"bid_quantity_{i}"])

        level_value = price * qty

        # if we can take the whole level
        if total_value + level_value <= money:
            total_value += level_value
            total_qty   += qty

        # otherwise take only the needed part
        else:
            remaining_money = money - total_value
            partial_qty = remaining_money / price
            total_value += partial_qty * price
            total_qty   += partial_qty
            break
     

    if total_qty == 0:
        return np.nan
    if abs(money - total_value)>0.05:
        return np.nan
    
    return total_value / total_qty



def f_ask(row, money):
    #Input Book.iloc[],money in shekel
    money=money*100
    total_value = 0.0
    total_qty = 0.0

    levels = [1, 2, 3, 4, 5]
    for i in levels:
        price = float(row[f"ask_price_{i}"])
        qty   = float(row[f"ask_quantity_{i}"])

        level_value = price * qty

        # if we can take the whole level
        if total_value + level_value <= money:
            total_value += level_value
            total_qty   += qty

        # otherwise take only the needed part
        else:
            remaining_money = money - total_value
            partial_qty = remaining_money / price
            total_value += partial_qty * price
            total_qty   += partial_qty
            break

    if total_qty == 0:
        return np.nan
    
    if abs(money - total_value )>0.05:
        return np.nan
    
    return total_value / total_qty

def interval_bid(row,money):
    if f_bid(row,money) == np.nan or f_bid(row,2000) == np.nan :
        return np.nan
    else:
        return  round( ( f_bid(row,2000)/f_bid(row,money)  -1 )*100 ,2)

def interval_ask(row,money):
    if f_ask(row,money) == np.nan or f_ask(row,2000) == np.nan :
        return np.nan
    else:
        return  round( ( f_ask(row,money)/f_ask(row,2000)  -1 )*100 ,2)

def interval_10k(row,money=10000):
    if f_ask(row,money) == np.nan or f_bid(row,money) == np.nan or  f_ask(row,money)<f_bid(row,10000):
        return np.nan
    else:
        return  round( ( f_ask(row,money)/f_bid(row,2000)  -1 )*100 ,2)

money_levels = [50000, 100000]
for m in money_levels:
    col_name = f"bid_interval_{int(m/1000)}K"
    df_Book1094044[col_name] = df_Book1094044.apply(
        lambda row: interval_bid(row, m),
        axis=1
    )
    col_name = f"ask_interval_{int(m/1000)}K"
    df_Book1094044[col_name] = df_Book1094044.apply(
        lambda row: interval_ask(row, m),
        axis=1
    )

df_Book1094044["interval_10K"] = df_Book1094044.apply(
    lambda row: interval_10k(row),
    axis=1
)
# ============================================================
# Run time estimator
# ============================================================
#### We used thath chunk!! 
df_Book1094044["created_at"] = pd.to_datetime(df_Book1094044["created_at"])
df_Book1094044 = df_Book1094044.sort_values("created_at")

df_Book1094044["day"] = df_Book1094044["created_at"].dt.date

df_Book1094044["delta_ms_day"] = (
    df_Book1094044["created_at"]
    - df_Book1094044.groupby("day")["created_at"].shift(-1)
).dt.total_seconds().mul(1000)*-1

mask_null = df_Book1094044["bid_interval_50K"].isna()

null_time_per_day_ms = (
    df_Book1094044.loc[mask_null]
    .groupby("day")["delta_ms_day"]
    .sum()
)
s=null_time_per_day_ms.sum()
total_time_ms = df_Book1094044["delta_ms_day"].sum()


# ============================================================
#  Create new fetures for the book 
#
# ============================================================

# ============================================================
# 1. bid_agg
#
# (V_bid_1 + ... + V_bid_5) / 1000
# ============================================================

df_Book1094044["bid_agg"] = (
    df_Book1094044[
        [
            "V_bid_1",
            "V_bid_2",
            "V_bid_3",
            "V_bid_4",
            "V_bid_5"
        ]
    ]
    .sum(
        axis=1,
        min_count=5
    )
    / 1000
)


# ============================================================
# 2. ask_agg
#
# (V_ask_1 + ... + V_ask_5) / 1000
# ============================================================

df_Book1094044["ask_agg"] = (
    df_Book1094044[
        [
            "V_ask_1",
            "V_ask_2",
            "V_ask_3",
            "V_ask_4",
            "V_ask_5"
        ]
    ]
    .sum(
        axis=1,
        min_count=5
    )
    / 1000
)


# ============================================================
# 3. BID WEIGHTED AVERAGE PRICE
# ============================================================

bid_weighted_price = (
    (
        df_Book1094044["bid_price_1"]
        * df_Book1094044["bid_quantity_1"]
    )
    +
    (
        df_Book1094044["bid_price_2"]
        * df_Book1094044["bid_quantity_2"]
    )
    +
    (
        df_Book1094044["bid_price_3"]
        * df_Book1094044["bid_quantity_3"]
    )
    +
    (
        df_Book1094044["bid_price_4"]
        * df_Book1094044["bid_quantity_4"]
    )
    +
    (
        df_Book1094044["bid_price_5"]
        * df_Book1094044["bid_quantity_5"]
    )
) / (
    df_Book1094044["bid_quantity_1"]
    + df_Book1094044["bid_quantity_2"]
    + df_Book1094044["bid_quantity_3"]
    + df_Book1094044["bid_quantity_4"]
    + df_Book1094044["bid_quantity_5"]
)


# ============================================================
# 4. bid_spread
#
# ((bid_price_1 / weighted_bid_price) - 1) * 100
# ============================================================

df_Book1094044["bid_spread"] = (
    (
        df_Book1094044["bid_price_1"]
        /
        bid_weighted_price
    )
    - 1
)


df_Book1094044["bid_spread"] = (
    df_Book1094044["bid_spread"]
    * 100
).round(2)


# ============================================================
# 5. ASK WEIGHTED AVERAGE PRICE
# ============================================================

ask_weighted_price = (
    (
        df_Book1094044["ask_price_1"]
        * df_Book1094044["ask_quantity_1"]
    )
    +
    (
        df_Book1094044["ask_price_2"]
        * df_Book1094044["ask_quantity_2"]
    )
    +
    (
        df_Book1094044["ask_price_3"]
        * df_Book1094044["ask_quantity_3"]
    )
    +
    (
        df_Book1094044["ask_price_4"]
        * df_Book1094044["ask_quantity_4"]
    )
    +
    (
        df_Book1094044["ask_price_5"]
        * df_Book1094044["ask_quantity_5"]
    )
) / (
    df_Book1094044["ask_quantity_1"]
    + df_Book1094044["ask_quantity_2"]
    + df_Book1094044["ask_quantity_3"]
    + df_Book1094044["ask_quantity_4"]
    + df_Book1094044["ask_quantity_5"]
)


# ============================================================
# 6. ask_spread
#
# ((weighted_ask_price / ask_price_1) - 1) * 100
# ============================================================

df_Book1094044["ask_spread"] = (
    (
        ask_weighted_price
        /
        df_Book1094044["ask_price_1"]
    )
    - 1
)


df_Book1094044["ask_spread"] = (
    df_Book1094044["ask_spread"]
    * 100
).round(2)


# ============================================================
# 7. distance_bid
#
# bid_agg / (interval_10K * bid_spread)
# ============================================================

df_Book1094044["distance_bid"] = (
    df_Book1094044["bid_agg"]
    /
    (
        df_Book1094044["interval_10K"]
        *
        df_Book1094044["bid_spread"]
    )
)


# ============================================================
# 8. distance_ask
#
# ask_agg / (interval_10K * ask_spread)
# ============================================================

df_Book1094044["distance_ask"] = (
    df_Book1094044["ask_agg"]
    /
    (
        df_Book1094044["interval_10K"]
        *
        df_Book1094044["ask_spread"]
    )
)


# ============================================================
# 9. distance_bid_hat
#
# bid_agg / bid_spread
#
# This removes interval_10K from the distance calculation.
# ============================================================

df_Book1094044["distance_bid_hat"] = (
    df_Book1094044["bid_agg"]
    /
    df_Book1094044["bid_spread"]
)


# ============================================================
# 10. distance_ask_hat
#
# ask_agg / ask_spread
#
# This removes interval_10K from the distance calculation.
# ============================================================

df_Book1094044["distance_ask_hat"] = (
    df_Book1094044["ask_agg"]
    /
    df_Book1094044["ask_spread"]
)


# ============================================================
# CLEAN inf / -inf
#
# For example:
#
# if bid_spread = 0
# bid_agg / bid_spread -> inf
#
# Replace these with NaN.
# ============================================================

new_columns = [
    "bid_agg",
    "ask_agg",
    "bid_spread",
    "ask_spread",
    "distance_bid",
    "distance_ask",
    "distance_bid_hat",
    "distance_ask_hat"
]


df_Book1094044[
    new_columns
] = df_Book1094044[
    new_columns
].replace(
    [
        np.inf,
        -np.inf
    ],
    np.nan
)


import numpy as np
import pandas as pd


# ============================================================
# ROLLING 3 TRADING DAYS -> PREDICT NEXT 2 HOURS
#
# STAGE:
#
# B = MODE 1
#
#     distance_bid < rolling Q2(distance_bid)
#     AND
#     distance_ask_hat > rolling Q25(distance_ask_hat)
#
#
# A = MODE 2
#
#     distance_ask < rolling Q2(distance_ask)
#     AND
#     distance_bid_hat > rolling Q25(distance_bid_hat)
#
#
# W = MODE 3
#
#     distance_bid < rolling Q2(distance_bid)
#     AND
#     distance_ask < rolling Q2(distance_ask)
#
#
# N = none of the above
#
#
# IMPORTANT:
#
# If MODE 3 overlaps MODE 1 / MODE 2:
#
#     W gets priority.
#
# Priority:
#
#     W -> B -> A -> N
#
#
# After Stage is created:
#
# Filter Stage == B
#
# For every 2-hour prediction window calculate:
#
# bid_aggK
# bid_spread
# air
# ask_amount
# Ask%
# Time Ask%
# ask_spread
# ask_aggK
#
#
# IMPORTANT:
#
# delta_ms_day is NOT recalculated.
#
# We use the original delta_ms_day already attached
# to each row in df_Book1094044.
# ============================================================


# ============================================================
# PARAMETERS
# ============================================================

ROLLING_TRADING_DAYS = 3

PREDICTION_HOURS = 2

# Your book dataframe is already filtered after 10:10.
# Prediction windows will therefore be:
#
# 10:10 -> 12:10
# 12:10 -> 14:10
# 14:10 -> 16:10
# etc.
#
PREDICTION_DAY_START = "10:10"


# ============================================================
# DATAFRAME
# ============================================================

df = df_Book1094044.copy()


# ============================================================
# CLEAN created_at
# ============================================================

df["created_at"] = pd.to_datetime(
    df["created_at"],
    errors="coerce"
)


df = df.dropna(
    subset=[
        "created_at"
    ]
).copy()


df = (
    df
    .sort_values(
        "created_at"
    )
    .reset_index(
        drop=True
    )
)


# ============================================================
# TRADING DATE
# ============================================================

df["trading_date"] = (
    df["created_at"]
    .dt
    .normalize()
)


# ============================================================
# NUMERIC COLUMNS
# ============================================================

required_numeric_cols = [
    "distance_bid",
    "distance_ask",
    "distance_bid_hat",
    "distance_ask_hat",
    "bid_agg",
    "bid_spread",
    "interval_10K",
    "ask_spread",
    "ask_agg",
    "delta_ms_day"
]


for col in required_numeric_cols:

    if col not in df.columns:

        raise ValueError(
            f"Missing required column: {col}"
        )


    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )


    df[col] = df[col].replace(
        [
            np.inf,
            -np.inf
        ],
        np.nan
    )


# ============================================================
# VERIFY interval_ask EXISTS
# ============================================================

if "interval_ask" not in globals():

    raise ValueError(
        "interval_ask() is not defined. "
        "Run your interval_ask function before this chunk."
    )


# ============================================================
# WEIGHTED QUANTILE
# ============================================================

def weighted_quantile(
    values,
    weights,
    q
):

    values = np.asarray(
        values,
        dtype=float
    )


    weights = np.asarray(
        weights,
        dtype=float
    )


    valid = (
        np.isfinite(values)
        &
        np.isfinite(weights)
        &
        (weights > 0)
    )


    values = values[
        valid
    ]


    weights = weights[
        valid
    ]


    if values.size == 0:

        return np.nan


    sorter = np.argsort(
        values
    )


    values = values[
        sorter
    ]


    weights = weights[
        sorter
    ]


    cumulative_weights = np.cumsum(
        weights
    )


    cutoff = (
        q
        *
        weights.sum()
    )


    index = np.searchsorted(
        cumulative_weights,
        cutoff,
        side="left"
    )


    index = min(
        index,
        len(values) - 1
    )


    return float(
        values[
            index
        ]
    )


# ============================================================
# WEIGHTED MEDIAN
# ============================================================

def weighted_median_df(
    df_input,
    value_col,
    weight_col="delta_ms_day"
):

    if df_input.empty:

        return np.nan


    values = pd.to_numeric(
        df_input[
            value_col
        ],
        errors="coerce"
    )


    weights = pd.to_numeric(
        df_input[
            weight_col
        ],
        errors="coerce"
    )


    valid = (
        values.notna()
        &
        weights.notna()
        &
        np.isfinite(
            values
        )
        &
        np.isfinite(
            weights
        )
        &
        (weights > 0)
    )


    if valid.sum() == 0:

        return np.nan


    return weighted_quantile(

        values=values.loc[
            valid
        ],

        weights=weights.loc[
            valid
        ],

        q=0.50
    )


# ============================================================
# TIME COVERAGE
#
# IMPORTANT:
#
# Uses existing original delta_ms_day.
#
# It is NOT recalculated after Stage-B filtering.
# ============================================================

def calculate_time_coverage_pct(
    df_input,
    interval_col,
    weight_col="delta_ms_day"
):

    if df_input.empty:

        return np.nan


    weights = pd.to_numeric(
        df_input[
            weight_col
        ],
        errors="coerce"
    )


    interval_values = pd.to_numeric(
        df_input[
            interval_col
        ],
        errors="coerce"
    )


    valid_time = (
        weights.notna()
        &
        np.isfinite(
            weights
        )
        &
        (weights > 0)
    )


    total_time_ms = (
        weights.loc[
            valid_time
        ]
        .sum()
    )


    if total_time_ms <= 0:

        return np.nan


    available = (
        valid_time
        &
        interval_values.notna()
        &
        np.isfinite(
            interval_values
        )
    )


    available_time_ms = (
        weights.loc[
            available
        ]
        .sum()
    )


    return float(

        100.0
        *
        available_time_ms
        /
        total_time_ms
    )


# ============================================================
# ROUND K
# ============================================================

def round_k(
    value
):

    if pd.isna(
        value
    ):

        return np.nan


    return int(
        round(
            value
        )
    )


# ============================================================
# SAFE QUANTILE
# ============================================================

def safe_quantile(
    series,
    q
):

    values = pd.to_numeric(
        series,
        errors="coerce"
    )


    values = values.replace(
        [
            np.inf,
            -np.inf
        ],
        np.nan
    )


    values = values.dropna()


    if values.empty:

        return np.nan


    return float(
        values.quantile(
            q
        )
    )


# ============================================================
# OUTPUT COLUMNS
# ============================================================

df["stage"] = "N"

df["stage_ready"] = False


# ------------------------------------------------------------
# Prediction information
# ------------------------------------------------------------

df["prediction_window_id"] = pd.NA

df["prediction_start"] = pd.NaT

df["prediction_end"] = pd.NaT


# ------------------------------------------------------------
# Rolling training information
# ------------------------------------------------------------

df["rolling_train_start"] = pd.NaT

df["rolling_train_end"] = pd.NaT

df["rolling_train_rows"] = np.nan


# ------------------------------------------------------------
# Rolling thresholds
# ------------------------------------------------------------

df["rolling_distance_bid_q2"] = np.nan

df["rolling_distance_ask_q2"] = np.nan

df["rolling_distance_bid_hat_q25"] = np.nan

df["rolling_distance_ask_hat_q25"] = np.nan


# ------------------------------------------------------------
# Stage B dynamic interval information
# ------------------------------------------------------------

df["stage_B_ask_amountK"] = np.nan

df["stage_B_dynamic_ask_interval"] = np.nan


# ============================================================
# TRADING DAYS
# ============================================================

trading_dates = sorted(
    df[
        "trading_date"
    ]
    .dropna()
    .unique()
)


print()
print("=" * 110)
print(
    "ROLLING 3 TRADING DAYS -> "
    "PREDICT NEXT 2 HOURS"
)
print("=" * 110)

print(
    "Trading dates:",
    len(
        trading_dates
    )
)

print(
    "Rolling training days:",
    ROLLING_TRADING_DAYS
)

print(
    "Prediction horizon:",
    f"{PREDICTION_HOURS} hours"
)

print(
    "Prediction day start:",
    PREDICTION_DAY_START
)

print()


# ============================================================
# STORE INFORMATION ABOUT EVERY PREDICTION WINDOW
# ============================================================

prediction_windows = []


prediction_window_id = 0


# ============================================================
# ROLLING WALK-FORWARD
# ============================================================

for date_position in range(
    ROLLING_TRADING_DAYS,
    len(
        trading_dates
    )
):


    # ========================================================
    # CURRENT PREDICTION DATE
    # ========================================================

    prediction_date = pd.Timestamp(
        trading_dates[
            date_position
        ]
    ).normalize()


    # ========================================================
    # TRADING DATE 3 DAYS BACK
    #
    # Example:
    #
    # current date position = 10
    #
    # rolling start date = trading date position 7
    # ========================================================

    rolling_start_date = pd.Timestamp(

        trading_dates[
            date_position
            -
            ROLLING_TRADING_DAYS
        ]

    ).normalize()


    # ========================================================
    # CURRENT DAY DATA
    # ========================================================

    current_day_mask = (

        df[
            "trading_date"
        ]
        ==
        prediction_date

    )


    current_day_df = df.loc[
        current_day_mask
    ].copy()


    if current_day_df.empty:

        continue


    current_day_last_time = (
        current_day_df[
            "created_at"
        ]
        .max()
    )


    # ========================================================
    # FIRST 2-HOUR PREDICTION WINDOW
    # ========================================================

    prediction_clock = pd.to_datetime(
        PREDICTION_DAY_START
    ).time()


    prediction_start = pd.Timestamp.combine(
        prediction_date.date(),
        prediction_clock
    )


    # ========================================================
    # MOVE THROUGH THE DAY IN 2-HOUR BLOCKS
    # ========================================================

    while (
        prediction_start
        <=
        current_day_last_time
    ):


        prediction_end = (

            prediction_start
            +
            pd.Timedelta(
                hours=PREDICTION_HOURS
            )

        )


        # ====================================================
        # ROLLING TRAIN START
        #
        # Same clock time,
        # 3 trading days earlier.
        #
        #
        # Example:
        #
        # Prediction:
        #
        # 2026-08-20 12:10 -> 14:10
        #
        #
        # Training:
        #
        # 2026-08-17 12:10
        #
        # until
        #
        # strictly before
        # 2026-08-20 12:10
        #
        #
        # This means:
        #
        # No information from the prediction period
        # is used to create the thresholds.
        # ====================================================

        rolling_train_start = (
            pd.Timestamp.combine(
                rolling_start_date.date(),
                prediction_start.time()
            )
        )


        rolling_train_end = (
            prediction_start
        )


        # ====================================================
        # TRAINING DATA
        # ====================================================

        train_mask = (

            (
                df[
                    "created_at"
                ]
                >=
                rolling_train_start
            )

            &

            (
                df[
                    "created_at"
                ]
                <
                rolling_train_end
            )

        )


        train_df = df.loc[
            train_mask
        ].copy()


        # ====================================================
        # CURRENT 2-HOUR PREDICTION BLOCK
        # ====================================================

        prediction_mask = (

            (
                df[
                    "trading_date"
                ]
                ==
                prediction_date
            )

            &

            (
                df[
                    "created_at"
                ]
                >=
                prediction_start
            )

            &

            (
                df[
                    "created_at"
                ]
                <
                prediction_end
            )

        )


        prediction_indices = df.index[
            prediction_mask
        ]


        # ----------------------------------------------------
        # No observations in this 2-hour block
        # ----------------------------------------------------

        if len(
            prediction_indices
        ) == 0:

            prediction_start = (
                prediction_end
            )

            continue


        # ====================================================
        # LEARN QUANTILES FROM ROLLING 3-DAY TRAINING DATA
        # ====================================================

        distance_bid_q2 = safe_quantile(

            train_df[
                "distance_bid"
            ],

            0.02
        )


        distance_ask_q2 = safe_quantile(

            train_df[
                "distance_ask"
            ],

            0.02
        )


        distance_bid_hat_q25 = safe_quantile(

            train_df[
                "distance_bid_hat"
            ],

            0.25
        )


        distance_ask_hat_q25 = safe_quantile(

            train_df[
                "distance_ask_hat"
            ],

            0.25
        )


        thresholds = [

            distance_bid_q2,

            distance_ask_q2,

            distance_bid_hat_q25,

            distance_ask_hat_q25

        ]


        thresholds_ready = all(

            pd.notna(
                value
            )

            for value in thresholds
        )


        # ====================================================
        # NEW PREDICTION WINDOW ID
        # ====================================================

        prediction_window_id += 1


        # ====================================================
        # SAVE WINDOW INFORMATION TO DATAFRAME
        # ====================================================

        df.loc[
            prediction_indices,
            "prediction_window_id"
        ] = prediction_window_id


        df.loc[
            prediction_indices,
            "prediction_start"
        ] = prediction_start


        df.loc[
            prediction_indices,
            "prediction_end"
        ] = prediction_end


        df.loc[
            prediction_indices,
            "rolling_train_start"
        ] = rolling_train_start


        df.loc[
            prediction_indices,
            "rolling_train_end"
        ] = rolling_train_end


        df.loc[
            prediction_indices,
            "rolling_train_rows"
        ] = len(
            train_df
        )


        # ====================================================
        # SAVE THRESHOLDS
        # ====================================================

        df.loc[
            prediction_indices,
            "rolling_distance_bid_q2"
        ] = distance_bid_q2


        df.loc[
            prediction_indices,
            "rolling_distance_ask_q2"
        ] = distance_ask_q2


        df.loc[
            prediction_indices,
            "rolling_distance_bid_hat_q25"
        ] = distance_bid_hat_q25


        df.loc[
            prediction_indices,
            "rolling_distance_ask_hat_q25"
        ] = distance_ask_hat_q25


        # ====================================================
        # IF WE DO NOT HAVE ALL THRESHOLDS
        #
        # stage remains N
        # stage_ready remains False
        # ====================================================

        if not thresholds_ready:


            prediction_windows.append(
                {

                    "prediction_window_id":
                        prediction_window_id,

                    "prediction_date":
                        prediction_date,

                    "rolling_train_start":
                        rolling_train_start,

                    "rolling_train_end":
                        rolling_train_end,

                    "prediction_start":
                        prediction_start,

                    "prediction_end":
                        prediction_end,

                    "rolling_train_rows":
                        len(train_df),

                    "prediction_rows":
                        len(prediction_indices),

                    "thresholds_ready":
                        False,

                    "distance_bid_q2":
                        distance_bid_q2,

                    "distance_ask_q2":
                        distance_ask_q2,

                    "distance_bid_hat_q25":
                        distance_bid_hat_q25,

                    "distance_ask_hat_q25":
                        distance_ask_hat_q25
                }
            )


            prediction_start = (
                prediction_end
            )

            continue


        # ====================================================
        # PREDICTION BLOCK
        # ====================================================

        block_df = df.loc[
            prediction_indices
        ].copy()


        # ====================================================
        # MODE 1
        #
        # B
        # ====================================================

        mode_B_mask = (

            block_df[
                "distance_bid"
            ].notna()

            &

            block_df[
                "distance_ask_hat"
            ].notna()

            &

            (
                block_df[
                    "distance_bid"
                ]
                <
                distance_bid_q2
            )

            &

            (
                block_df[
                    "distance_ask_hat"
                ]
                >
                distance_ask_hat_q25
            )

        )


        # ====================================================
        # MODE 2
        #
        # A
        # ====================================================

        mode_A_mask = (

            block_df[
                "distance_ask"
            ].notna()

            &

            block_df[
                "distance_bid_hat"
            ].notna()

            &

            (
                block_df[
                    "distance_ask"
                ]
                <
                distance_ask_q2
            )

            &

            (
                block_df[
                    "distance_bid_hat"
                ]
                >
                distance_bid_hat_q25
            )

        )


        # ====================================================
        # MODE 3
        #
        # W
        # ====================================================

        mode_W_mask = (

            block_df[
                "distance_bid"
            ].notna()

            &

            block_df[
                "distance_ask"
            ].notna()

            &

            (
                block_df[
                    "distance_bid"
                ]
                <
                distance_bid_q2
            )

            &

            (
                block_df[
                    "distance_ask"
                ]
                <
                distance_ask_q2
            )

        )


        # ====================================================
        # CREATE STAGE
        #
        # Priority:
        #
        # W
        # B
        # A
        # N
        # ====================================================

        block_stage = np.select(

            condlist=[
                mode_W_mask,
                mode_B_mask,
                mode_A_mask
            ],

            choicelist=[
                "W",
                "B",
                "A"
            ],

            default="N"
        )


        # ====================================================
        # SAVE STAGE
        # ====================================================

        df.loc[
            prediction_indices,
            "stage"
        ] = block_stage


        df.loc[
            prediction_indices,
            "stage_ready"
        ] = True


        # ====================================================
        # SAVE WINDOW INFORMATION
        # ====================================================

        prediction_windows.append(
            {

                "prediction_window_id":
                    prediction_window_id,

                "prediction_date":
                    prediction_date,

                "rolling_train_start":
                    rolling_train_start,

                "rolling_train_end":
                    rolling_train_end,

                "prediction_start":
                    prediction_start,

                "prediction_end":
                    prediction_end,

                "rolling_train_rows":
                    len(train_df),

                "prediction_rows":
                    len(block_df),

                "thresholds_ready":
                    True,

                "distance_bid_q2":
                    distance_bid_q2,

                "distance_ask_q2":
                    distance_ask_q2,

                "distance_bid_hat_q25":
                    distance_bid_hat_q25,

                "distance_ask_hat_q25":
                    distance_ask_hat_q25,

                "N_rows":
                    int(
                        (
                            block_stage
                            ==
                            "N"
                        ).sum()
                    ),

                "B_rows":
                    int(
                        (
                            block_stage
                            ==
                            "B"
                        ).sum()
                    ),

                "A_rows":
                    int(
                        (
                            block_stage
                            ==
                            "A"
                        ).sum()
                    ),

                "W_rows":
                    int(
                        (
                            block_stage
                            ==
                            "W"
                        ).sum()
                    )
            }
        )


        # ====================================================
        # MOVE TO NEXT 2-HOUR PREDICTION WINDOW
        # ====================================================

        prediction_start = (
            prediction_end
        )


# ============================================================
# PREDICTION WINDOWS DATAFRAME
# ============================================================

prediction_windows_df = pd.DataFrame(
    prediction_windows
)


# ============================================================
# STAGE DISTRIBUTION
# ============================================================

stage_distribution_df = (

    df.loc[
        df[
            "stage_ready"
        ]
    ]

    .groupby(
        "stage"
    )

    .size()

    .rename(
        "rows"
    )

    .reset_index()

    .sort_values(
        "stage"
    )

    .reset_index(
        drop=True
    )
)


print()
print("=" * 110)
print("STAGE DISTRIBUTION")
print("=" * 110)

print(
    stage_distribution_df.to_string(
        index=False
    )
)

print()


# ============================================================
# FILTER STAGE B
# ============================================================

df_stage_B = (

    df.loc[
        (
            df[
                "stage_ready"
            ]
        )
        &
        (
            df[
                "stage"
            ]
            ==
            "B"
        )
    ]

    .copy()

)


print(
    "Total Stage B rows:",
    f"{len(df_stage_B):,}"
)

print()


# ============================================================
# STAGE B SUMMARY
#
# One row for each 2-hour prediction window.
#
#
# Requested calculations:
#
# bid_aggK
# bid_spread
# air
# ask_amount
# Ask%
# Time Ask%
# ask_spread
# ask_aggK
# ============================================================

stage_B_summary_rows = []


# ============================================================
# LOOP OVER PREDICTION WINDOWS
# ============================================================

ready_windows = (

    prediction_windows_df.loc[
        prediction_windows_df[
            "thresholds_ready"
        ]
        ==
        True
    ]

    .copy()

)


for _, window_row in ready_windows.iterrows():


    current_window_id = int(
        window_row[
            "prediction_window_id"
        ]
    )


    # ========================================================
    # EXACT STAGE B ROWS FOR THIS 2-HOUR WINDOW
    # ========================================================

    df_B_window = (

        df.loc[
            (
                df[
                    "prediction_window_id"
                ]
                ==
                current_window_id
            )

            &

            (
                df[
                    "stage"
                ]
                ==
                "B"
            )

            &

            (
                df[
                    "stage_ready"
                ]
            )
        ]

        .copy()

    )


    B_rows = len(
        df_B_window
    )


    # ========================================================
    # NO B ROWS
    # ========================================================

    if df_B_window.empty:


        stage_B_summary_rows.append(
            {

                "prediction_window_id":
                    current_window_id,

                "rolling_train_start":
                    window_row[
                        "rolling_train_start"
                    ],

                "rolling_train_end":
                    window_row[
                        "rolling_train_end"
                    ],

                "prediction_start":
                    window_row[
                        "prediction_start"
                    ],

                "prediction_end":
                    window_row[
                        "prediction_end"
                    ],

                "B_rows":
                    0,

                "bid_aggK":
                    np.nan,

                "bid_spread":
                    np.nan,

                "air":
                    np.nan,

                "ask_amount":
                    np.nan,

                "Ask%":
                    np.nan,

                "Time Ask%":
                    np.nan,

                "ask_spread":
                    np.nan,

                "ask_aggK":
                    np.nan

            }
        )


        continue


    # ========================================================
    # bid_aggK
    #
    # Simple median
    # ========================================================

    bid_agg_median = (

        pd.to_numeric(
            df_B_window[
                "bid_agg"
            ],
            errors="coerce"
        )
        .median()

    )


    bid_agg_k = round_k(
        bid_agg_median
    )


    # ========================================================
    # bid_spread
    #
    # Simple median
    # ========================================================

    bid_spread_median = (

        pd.to_numeric(
            df_B_window[
                "bid_spread"
            ],
            errors="coerce"
        )
        .median()

    )


    # ========================================================
    # AIR
    #
    # Simple median interval_10K
    # ========================================================

    air_median = (

        pd.to_numeric(
            df_B_window[
                "interval_10K"
            ],
            errors="coerce"
        )
        .median()

    )


    # ========================================================
    # ask_spread
    # ========================================================

    ask_spread_median = (

        pd.to_numeric(
            df_B_window[
                "ask_spread"
            ],
            errors="coerce"
        )
        .median()

    )


    # ========================================================
    # ask_aggK
    # ========================================================

    ask_agg_median = (

        pd.to_numeric(
            df_B_window[
                "ask_agg"
            ],
            errors="coerce"
        )
        .median()

    )


    ask_agg_k = round_k(
        ask_agg_median
    )


    # ========================================================
    # ask_amount = bid_aggK
    # ========================================================

    ask_amount_k = (
        bid_agg_k
    )


    # ========================================================
    # DYNAMIC ASK INTERVAL
    # ========================================================

    if pd.isna(
        ask_amount_k
    ):


        ask_pct = np.nan

        time_ask_pct = np.nan


    else:


        ask_amount_shekels = (

            int(
                ask_amount_k
            )
            *
            1000

        )


        # ----------------------------------------------------
        # Dynamic interval for each Stage-B row
        # ----------------------------------------------------

        df_B_window[
            "_stage_B_dynamic_ask_interval"
        ] = df_B_window.apply(

            lambda row,
            m=ask_amount_shekels:

            interval_ask(
                row,
                m
            ),

            axis=1
        )


        # ====================================================
        # Ask%
        #
        # Weighted median
        #
        # Weight =
        # ORIGINAL delta_ms_day
        # ====================================================

        ask_pct = weighted_median_df(

            df_input=df_B_window,

            value_col=(
                "_stage_B_dynamic_ask_interval"
            ),

            weight_col=(
                "delta_ms_day"
            )
        )


        # ====================================================
        # Time Ask%
        #
        # Again:
        #
        # ORIGINAL delta_ms_day
        #
        # NO recalculation after filtering Stage B.
        # ====================================================

        time_ask_pct = calculate_time_coverage_pct(

            df_input=df_B_window,

            interval_col=(
                "_stage_B_dynamic_ask_interval"
            ),

            weight_col=(
                "delta_ms_day"
            )
        )


        # ====================================================
        # SAVE DYNAMIC VALUES BACK INTO MAIN DATAFRAME
        # ====================================================

        df.loc[
            df_B_window.index,
            "stage_B_ask_amountK"
        ] = ask_amount_k


        df.loc[
            df_B_window.index,
            "stage_B_dynamic_ask_interval"
        ] = df_B_window[
            "_stage_B_dynamic_ask_interval"
        ]


    # ========================================================
    # SAVE SUMMARY
    # ========================================================

    stage_B_summary_rows.append(
        {

            "prediction_window_id":
                current_window_id,

            "rolling_train_start":
                window_row[
                    "rolling_train_start"
                ],

            "rolling_train_end":
                window_row[
                    "rolling_train_end"
                ],

            "prediction_start":
                window_row[
                    "prediction_start"
                ],

            "prediction_end":
                window_row[
                    "prediction_end"
                ],

            "B_rows":
                B_rows,

            "bid_aggK":
                bid_agg_k,

            "bid_spread":
                (
                    round(
                        bid_spread_median,
                        2
                    )
                    if pd.notna(
                        bid_spread_median
                    )
                    else np.nan
                ),

            "air":
                (
                    round(
                        air_median,
                        2
                    )
                    if pd.notna(
                        air_median
                    )
                    else np.nan
                ),

            "ask_amount":
                ask_amount_k,

            "Ask%":
                (
                    round(
                        ask_pct,
                        2
                    )
                    if pd.notna(
                        ask_pct
                    )
                    else np.nan
                ),

            "Time Ask%":
                (
                    round(
                        time_ask_pct,
                        0
                    )
                    if pd.notna(
                        time_ask_pct
                    )
                    else np.nan
                ),

            "ask_spread":
                (
                    round(
                        ask_spread_median,
                        2
                    )
                    if pd.notna(
                        ask_spread_median
                    )
                    else np.nan
                ),

            "ask_aggK":
                ask_agg_k

        }
    )


# ============================================================
# CREATE STAGE B SUMMARY DATAFRAME
# ============================================================

stage_B_summary_df = pd.DataFrame(
    stage_B_summary_rows
)


# ============================================================
# EXACT REQUESTED TABLE
#
# Only windows where Stage B actually exists
# ============================================================

stage_B_table = (

    stage_B_summary_df.loc[
        stage_B_summary_df[
            "B_rows"
        ]
        >
        0
    ]

    [
        [
            "bid_aggK",
            "bid_spread",
            "air",
            "ask_amount",
            "Ask%",
            "Time Ask%",
            "ask_spread",
            "ask_aggK"
        ]
    ]

    .reset_index(
        drop=True
    )

)


# ============================================================
# TABLE WITH WINDOW INFORMATION
#
# Recommended table because you can see which 2-hour
# prediction window generated each row.
# ============================================================

stage_B_table_with_windows = (

    stage_B_summary_df.loc[
        stage_B_summary_df[
            "B_rows"
        ]
        >
        0
    ]

    [
        [
            "prediction_window_id",
            "rolling_train_start",
            "rolling_train_end",
            "prediction_start",
            "prediction_end",
            "B_rows",
            "bid_aggK",
            "bid_spread",
            "air",
            "ask_amount",
            "Ask%",
            "Time Ask%",
            "ask_spread",
            "ask_aggK"
        ]
    ]

    .reset_index(
        drop=True
    )

)


# ============================================================
# SAVE FINAL DATAFRAME BACK TO df_Book1094044
#
# Now df_Book1094044 contains:
#
# stage
# stage_ready
# rolling thresholds
# prediction windows
# dynamic Stage-B interval
# ============================================================

df_Book1094044 = df.copy()


# ============================================================
# PRINT FORMATTERS
# ============================================================

formatters = {


    "bid_aggK":
        lambda x:
        "NaN"
        if pd.isna(x)
        else f"{int(x)}",


    "bid_spread":
        lambda x:
        "NaN"
        if pd.isna(x)
        else f"{x:.2f}",


    "air":
        lambda x:
        "NaN"
        if pd.isna(x)
        else f"{x:.2f}",


    "ask_amount":
        lambda x:
        "NaN"
        if pd.isna(x)
        else f"{int(x)}K",


    "Ask%":
        lambda x:
        "NaN"
        if pd.isna(x)
        else f"{x:.2f}",


    "Time Ask%":
        lambda x:
        "NaN"
        if pd.isna(x)
        else f"{x:.0f}",


    "ask_spread":
        lambda x:
        "NaN"
        if pd.isna(x)
        else f"{x:.2f}",


    "ask_aggK":
        lambda x:
        "NaN"
        if pd.isna(x)
        else f"{int(x)}"

}


# ============================================================
# PRINT ROLLING WINDOWS
# ============================================================

print()
print("=" * 145)
print("ROLLING / PREDICTION WINDOWS")
print("=" * 145)

if prediction_windows_df.empty:

    print(
        "No prediction windows created."
    )

else:

    print(

        prediction_windows_df[
            [
                "prediction_window_id",
                "rolling_train_start",
                "rolling_train_end",
                "prediction_start",
                "prediction_end",
                "rolling_train_rows",
                "prediction_rows",
                "thresholds_ready"
            ]
        ]
        .to_string(
            index=False
        )

    )


# ============================================================
# PRINT STAGE B TABLE
# ============================================================

print()
print("=" * 145)
print(
    "STAGE B RESULTS"
)
print("=" * 145)

print(
    "Rolling window: 3 trading days"
)

print(
    "Prediction window: 2 hours"
)

print(
    "Stage B = Mode 1"
)

print(
    "delta_ms_day: original values are used; "
    "NOT recalculated after Stage-B filtering."
)

print()


if stage_B_table.empty:

    print(
        "No Stage B rows found."
    )

else:

    print(

        stage_B_table.to_string(

            index=False,

            formatters=formatters

        )

    )


print()
print()


# ============================================================
# OPTIONAL:
# SEE STAGE FOR EACH BOOK ROW
# ============================================================

stage_columns = [

    "created_at",

    "prediction_window_id",

    "rolling_train_start",

    "rolling_train_end",

    "prediction_start",

    "prediction_end",

    "rolling_distance_bid_q2",

    "rolling_distance_ask_q2",

    "rolling_distance_bid_hat_q25",

    "rolling_distance_ask_hat_q25",

    "stage_ready",

    "stage"

]


print("=" * 145)
print(
    "SAMPLE OF ROW-LEVEL STAGES"
)
print("=" * 145)

print(

    df_Book1094044[
        stage_columns
    ]
    .tail(
        30
    )
    .to_string(
        index=False
    )

)
df_Book1094044.to_csv("df_Stage_Book224014.csv")
# ============================================================

# RF MODEL + PLOT SELECTED DAY + SAVE HTML

#

# What this chunk does:

#

# 1. Builds model_df from event_agg_df + event_result_df.

# 2. Lets you choose:

#       - TARGET_COL = "Y_hat_at_p_t_plus_2" or "Y_hat"

#       - SELECTED_FEATURES

#       - CLASS_WEIGHT_CHOICE

# 3. Trains RandomForest.

# 4. Predicts event-level RF labels on event_agg_df.

# 5. Merges RF predictions into event_result_df.

# 6. Creates Plotly chart for selected DAY_X.

# 7. Saves the chart as HTML.

#

# Assumes these dataframes already exist:

#       event_agg_df

#       event_result_df

# ============================================================





# ============================================================

# IMPORTS

# ============================================================



import time

from pathlib import Path



import numpy as np

import pandas as pd



import plotly.graph_objects as go

from plotly.subplots import make_subplots



from sklearn.metrics import (

    classification_report,

    confusion_matrix,

    accuracy_score,

)

from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier



try:

    display

except NameError:

    from IPython.display import display





chunk_start_time = time.perf_counter()





# ============================================================

# 0. USER SETTINGS

# ============================================================



# ------------------------------------------------------------

# Choose day to plot

# ------------------------------------------------------------



DAY_X = "2026-03-24"





# ------------------------------------------------------------

# Choose target

#

# Option 1:

#   TARGET_COL = "Y_hat_at_p_t_plus_2"

#

# Option 2:

#   TARGET_COL = "Y_hat"

# ------------------------------------------------------------



TARGET_COL = "Y_hat_at_p_t_plus_2"

# TARGET_COL = "Y_hat"





# ------------------------------------------------------------

# If TARGET_COL = "Y_hat_at_p_t_plus_2",

# the target is taken from event_result_df 2 minutes after event_start.

# ------------------------------------------------------------



FORWARD_MINUTES = 2





# ------------------------------------------------------------

# Choose features here

# ------------------------------------------------------------



SELECTED_FEATURES = [

    "diff1",

#    "diff99",

    "vwap_slope1",

#    "vwap_slope99",

#    "z_score_L",

#    "z_score_H",

#    "Stage_time_A",

    "Stage_time_B",

#    "Stage_time_W",

    "dummy_A",

#    "dummy_B",

#    "dummy_W",

#  "pct_change_p_t_vs_p_t_minus_2",

#    "pct_change_p_t_plus_2_vs_p_t",

#    "pct_change_p_t_plus_2_vs_p_t_minus_2"

]





# Examples:

# SELECTED_FEATURES = ["diff1", "pct_change_p_t_vs_p_t_minus_2"]

# SELECTED_FEATURES = ["z_score_H", "Stage_time_A", "pct_change_p_t_vs_p_t_minus_2"]





# ------------------------------------------------------------

# Choose class weight

#

# Examples:

#   CLASS_WEIGHT_CHOICE = "balanced_subsample"

#   CLASS_WEIGHT_CHOICE = "balanced"

#   CLASS_WEIGHT_CHOICE = None

#   CLASS_WEIGHT_CHOICE = {-2: 8.0, 0: 1.0, 2: 8.0}

# ------------------------------------------------------------



CLASS_WEIGHT_CHOICE = {

    -2: 8.0,

     0: 1.0,

     2: 8.0,

}



# CLASS_WEIGHT_CHOICE = "balanced_subsample"

# CLASS_WEIGHT_CHOICE = None





# ------------------------------------------------------------

# Random forest parameters

# ------------------------------------------------------------



RANDOM_STATE = 42

LABELS = [-2, 0, 2]



RF_N_ESTIMATORS = 1500

RF_MAX_FEATURES = None

RF_MAX_DEPTH = None

RF_MIN_SAMPLES_LEAF = 1

RF_CRITERION = "entropy"





# ------------------------------------------------------------

# Train / validation / test split

# ------------------------------------------------------------



TEST_SIZE = 0.30

VALIDATION_SIZE_FROM_TRAIN_VAL = 0





# ------------------------------------------------------------

# Plot settings

# ------------------------------------------------------------



SHOW_EVENT_AREAS = True

SHOW_VOLUME_POINTS = True

SHOW_CONFIRM_POINTS = True

SHOW_MOVE_OUTLIERS = True



# Y comes from this column in event_result_df

Y_COL_IN_EVENT_RESULT_DF = "Y"



# Show Y markers on price chart

SHOW_Y_MARKERS_ON_PRICE_CHART = True



# Show RF prediction as text labels on price chart

SHOW_RF_LABELS_ON_PRICE_CHART = True



# RF prediction column used for chart labels

RF_LABEL_COL = "RF_pred_selected_target"





# ------------------------------------------------------------

# Save HTML

# ------------------------------------------------------------



SAVE_HTML = True



OUTPUT_DIR = Path.home() / "model_outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)



HTML_FILE_NAME = f"rf_prediction_plot_{TARGET_COL}_{DAY_X}.html"

HTML_OUTPUT_PATH = OUTPUT_DIR / HTML_FILE_NAME





# ============================================================

# 1. CHECK INPUT DATAFRAMES

# ============================================================



if "event_agg_df" not in globals():

    raise ValueError("Missing dataframe: event_agg_df")



if "event_result_df" not in globals():

    raise ValueError("Missing dataframe: event_result_df")





# ============================================================

# 2. HELPER FUNCTIONS

# ============================================================



def map_y_to_y_hat(y_series):

    """

    Convert original Y in {-2, -1, 0, 1, 2}

    into Y_hat in {-2, 0, 2}.

    """

    return y_series.map({

        -2: -2,

        -1: 0,

         0: 0,

         1: 0,

         2: 2,

    })





def make_customdata_object(df, custom_cols):

    """

    Fix for DTypePromotionError.

    Allows datetime + float + int columns together in Plotly customdata.

    """

    tmp = df.copy()



    for col in custom_cols:

        if col not in tmp.columns:

            tmp[col] = np.nan



    return tmp[custom_cols].astype(object).to_numpy()





def safe_divide(numerator, denominator):

    if denominator == 0:

        return 0.0



    return numerator / denominator





def fbeta_from_precision_recall(precision, recall, beta=1.0):

    if precision == 0 and recall == 0:

        return 0.0



    beta2 = beta ** 2

    denominator = (beta2 * precision) + recall



    if denominator == 0:

        return 0.0



    return (

        (1.0 + beta2) * precision * recall / denominator

    )





def make_confusion_tables(y_true, y_pred):

    cm_df = pd.DataFrame(

        confusion_matrix(

            y_true,

            y_pred,

            labels=LABELS,

        ),

        index=["true_-2", "true_0", "true_2"],

        columns=["pred_-2", "pred_0", "pred_2"],

    )



    cm_norm_df = cm_df.div(

        cm_df.sum(axis=1).replace(0, np.nan),

        axis=0,

    )



    return cm_df, cm_norm_df





def simple_extreme_score(y_true, y_pred, beta=1.0):

    """

    Simple diagnostic score.

    You can replace this later with your alpha/beta score if needed.

    """



    report = classification_report(

        y_true,

        y_pred,

        labels=LABELS,

        zero_division=0,

        output_dict=True,

    )



    p_neg = report.get("-2", {}).get("precision", 0.0)

    r_neg = report.get("-2", {}).get("recall", 0.0)



    p_zero = report.get("0", {}).get("precision", 0.0)

    r_zero = report.get("0", {}).get("recall", 0.0)



    p_pos = report.get("2", {}).get("precision", 0.0)

    r_pos = report.get("2", {}).get("recall", 0.0)



    f_neg = fbeta_from_precision_recall(p_neg, r_neg, beta=beta)

    f_zero = fbeta_from_precision_recall(p_zero, r_zero, beta=beta)

    f_pos = fbeta_from_precision_recall(p_pos, r_pos, beta=beta)



    custom_score_base = (

        f_neg +

        0.5 * f_zero +

        f_pos

    ) / 2.5



    cm = confusion_matrix(

        y_true,

        y_pred,

        labels=LABELS,

    )



    true_neg_pred_neg = cm[0, 0]

    true_neg_pred_zero = cm[0, 1]

    true_neg_pred_pos = cm[0, 2]



    true_zero_pred_neg = cm[1, 0]

    true_zero_pred_zero = cm[1, 1]

    true_zero_pred_pos = cm[1, 2]



    true_pos_pred_neg = cm[2, 0]

    true_pos_pred_zero = cm[2, 1]

    true_pos_pred_pos = cm[2, 2]



    g1 = safe_divide(

        true_neg_pred_neg,

        true_neg_pred_neg + true_pos_pred_neg,

    )



    g2 = safe_divide(

        true_pos_pred_pos,

        true_pos_pred_pos + true_neg_pred_pos,

    )



    custom_score = (

        f_neg +

        0.5 * f_zero +

        f_pos +

        2.0 * g1 +

        2.0 * g2

    ) / 6.5



    return {

        "custom_score": custom_score,

        "custom_score_base": custom_score_base,



        "precision_-2": p_neg,

        "recall_-2": r_neg,

        "fbeta_-2": f_neg,



        "precision_0": p_zero,

        "recall_0": r_zero,

        "fbeta_0": f_zero,



        "precision_2": p_pos,

        "recall_2": r_pos,

        "fbeta_2": f_pos,



        "g1_extreme_down_direction_score": g1,

        "g2_extreme_up_direction_score": g2,



        "accuracy": accuracy_score(y_true, y_pred),

        "macro_f1": report.get("macro avg", {}).get("f1-score", 0.0),

        "weighted_f1": report.get("weighted avg", {}).get("f1-score", 0.0),

    }





# ============================================================

# 3. CLEAN event_result_df

# ============================================================



minute_df = event_result_df.copy()



if "time" not in minute_df.columns and "created_at" in minute_df.columns:

    minute_df = minute_df.rename(columns={"created_at": "time"})



required_minute_cols = [

    "time",

    "price_1m",

]



missing_minute_cols = [

    col for col in required_minute_cols

    if col not in minute_df.columns

]



if missing_minute_cols:

    raise ValueError(f"Missing columns in event_result_df: {missing_minute_cols}")



minute_df["time"] = pd.to_datetime(

    minute_df["time"],

    errors="coerce",

)



if "target_date" in minute_df.columns:

    minute_df["target_date"] = pd.to_datetime(

        minute_df["target_date"],

        errors="coerce",

    ).dt.normalize()

else:

    minute_df["target_date"] = minute_df["time"].dt.normalize()



minute_df["price_1m"] = pd.to_numeric(

    minute_df["price_1m"],

    errors="coerce",

)



# Create Y_hat if missing

if "Y_hat" not in minute_df.columns:



    if "Y" not in minute_df.columns:

        raise ValueError("event_result_df must contain either Y_hat or Y.")



    minute_df["Y"] = pd.to_numeric(

        minute_df["Y"],

        errors="coerce",

    )



    minute_df["Y_hat"] = map_y_to_y_hat(minute_df["Y"])



else:

    minute_df["Y_hat"] = pd.to_numeric(

        minute_df["Y_hat"],

        errors="coerce",

    )



minute_df = minute_df.dropna(

    subset=[

        "time",

        "target_date",

        "price_1m",

        "Y_hat",

    ]

).copy()



minute_df["Y_hat"] = minute_df["Y_hat"].astype(int)



minute_df = minute_df.sort_values(

    ["target_date", "time"]

).reset_index(drop=True)





# ============================================================

# 4. CLEAN event_agg_df

# ============================================================



event_df = event_agg_df.copy()



required_event_cols = [

    "target_date",

    "event_id",

    "event_start",

]



missing_event_cols = [

    col for col in required_event_cols

    if col not in event_df.columns

]



if missing_event_cols:

    raise ValueError(f"Missing columns in event_agg_df: {missing_event_cols}")



event_df["target_date"] = pd.to_datetime(

    event_df["target_date"],

    errors="coerce",

).dt.normalize()



event_df["event_id"] = pd.to_numeric(

    event_df["event_id"],

    errors="coerce",

)



event_df["event_start"] = pd.to_datetime(

    event_df["event_start"],

    errors="coerce",

)



event_df = event_df.dropna(

    subset=[

        "target_date",

        "event_id",

        "event_start",

    ]

).copy()



event_df["event_id"] = event_df["event_id"].astype(int)



event_df = event_df.sort_values(

    ["target_date", "event_start", "event_id"]

).reset_index(drop=True)





# ============================================================

# 5. BUILD model_df BASED ON TARGET_COL

# ============================================================



if TARGET_COL == "Y_hat_at_p_t_plus_2":



    event_df_for_model = event_df.copy()



    # Avoid accidental leakage from old target columns

    drop_cols = [

        col for col in ["Y_hat", "Y_agg", "Y"]

        if col in event_df_for_model.columns

    ]



    event_df_for_model = event_df_for_model.drop(

        columns=drop_cols,

        errors="ignore",

    )



    event_df_for_model["p_t_plus_2_requested_time"] = (

        event_df_for_model["event_start"] + pd.Timedelta(minutes=FORWARD_MINUTES)

    )



    left = event_df_for_model.sort_values(

        ["target_date", "p_t_plus_2_requested_time"]

    ).reset_index(drop=True)



    right = minute_df[

        [

            "target_date",

            "time",

            "price_1m",

            "Y_hat",

        ]

    ].copy()



    right = right.rename(columns={

        "time": "p_t_plus_2_actual_time",

        "price_1m": "p_t_plus_2_price_1m_from_event_result_df",

        "Y_hat": TARGET_COL,

    })



    right = right.sort_values(

        ["target_date", "p_t_plus_2_actual_time"]

    ).reset_index(drop=True)



    merged_parts = []



    for target_date, left_g in left.groupby("target_date", sort=True):



        right_g = right[

            right["target_date"].eq(target_date)

        ].copy()



        left_g = left_g.sort_values(

            "p_t_plus_2_requested_time"

        ).reset_index(drop=True)



        if right_g.empty:



            merged_g = left_g.copy()

            merged_g["p_t_plus_2_actual_time"] = pd.NaT

            merged_g["p_t_plus_2_price_1m_from_event_result_df"] = np.nan

            merged_g[TARGET_COL] = np.nan



        else:



            right_g = right_g.sort_values(

                "p_t_plus_2_actual_time"

            ).reset_index(drop=True)



            merged_g = pd.merge_asof(

                left_g.drop(columns=["target_date"]),

                right_g.drop(columns=["target_date"]),

                left_on="p_t_plus_2_requested_time",

                right_on="p_t_plus_2_actual_time",

                direction="forward",

                tolerance=pd.Timedelta(minutes=1),

            )



            merged_g["target_date"] = target_date



        merged_parts.append(merged_g)



    model_df = pd.concat(

        merged_parts,

        ignore_index=True,

    )



elif TARGET_COL == "Y_hat":



    model_df = event_df.copy()



    if "Y_hat" in model_df.columns:



        model_df["Y_hat"] = pd.to_numeric(

            model_df["Y_hat"],

            errors="coerce",

        )



    elif "Y" in model_df.columns:



        model_df["Y"] = pd.to_numeric(

            model_df["Y"],

            errors="coerce",

        )



        model_df["Y_hat"] = map_y_to_y_hat(model_df["Y"])



    else:



        if "event_id" not in minute_df.columns:

            raise ValueError(

                "TARGET_COL='Y_hat' but event_agg_df has no Y_hat/Y, "

                "and event_result_df has no event_id to aggregate labels."

            )



        label_keys = ["event_id"]



        if "target_date" in model_df.columns and "target_date" in minute_df.columns:

            label_keys = ["event_id", "target_date"]



        event_labels = (

            minute_df

            .dropna(subset=["Y_hat"])

            .sort_values("time")

            .groupby(label_keys, as_index=False)

            .agg(Y_hat=("Y_hat", "first"))

        )



        model_df = model_df.merge(

            event_labels,

            on=label_keys,

            how="left",

        )



else:

    raise ValueError(

        "TARGET_COL must be either 'Y_hat_at_p_t_plus_2' or 'Y_hat'."

    )





# Move target_date to front if exists

front_cols = ["target_date"]

other_cols = [

    col for col in model_df.columns

    if col not in front_cols

]



model_df = model_df[front_cols + other_cols].copy()





# ============================================================

# 6. CLEAN TARGET + FEATURES

# ============================================================



if TARGET_COL not in model_df.columns:

    raise ValueError(f"TARGET_COL={TARGET_COL} was not created.")



model_df[TARGET_COL] = pd.to_numeric(

    model_df[TARGET_COL],

    errors="coerce",

)



model_df = model_df.dropna(

    subset=[TARGET_COL]

).copy()



model_df[TARGET_COL] = model_df[TARGET_COL].astype(int)



model_df = model_df[

    model_df[TARGET_COL].isin(LABELS)

].copy()



missing_features = [

    col for col in SELECTED_FEATURES

    if col not in model_df.columns

]



if missing_features:

    raise ValueError(

        "Missing selected features in model_df:\n"

        f"{missing_features}"

    )



for col in SELECTED_FEATURES:

    model_df[col] = pd.to_numeric(

        model_df[col],

        errors="coerce",

    )



print("=" * 120)

print("MODEL_DF CREATED")

print("=" * 120)

print("model_df rows:", len(model_df))

print("Target:", TARGET_COL)



print("\nTarget distribution:")

display(

    model_df[TARGET_COL]

    .value_counts()

    .sort_index()

    .rename_axis(TARGET_COL)

    .reset_index(name="count")

)



print("\nSelected features:")

print(SELECTED_FEATURES)



print("\nMissing values per selected feature:")

display(

    model_df[SELECTED_FEATURES]

    .isna()

    .sum()

    .rename_axis("feature")

    .reset_index(name="missing_count")

)





# ============================================================

# 7. PREPARE ALL DATA FOR TRAINING — NO VALIDATION / TEST SPLIT

# ============================================================



# In this version there is NO train / validation / test split.

# We train one RF model on all model_df rows and use it for plotting.

# This is good for visualization / debugging, not for unbiased evaluation.



df_model_base = model_df.copy()



X_all = df_model_base[SELECTED_FEATURES].replace(

    [np.inf, -np.inf],

    np.nan,

)



y_all_final = df_model_base[TARGET_COL].astype(int)



print("\nTraining class distribution — all model_df:")

display(

    y_all_final.value_counts()

    .sort_index()

    .rename_axis(TARGET_COL)

    .reset_index(name="count")

)



# ============================================================

# 8. MODEL BUILDER

# ============================================================



def build_rf_model():

    return Pipeline([

        ("imputer", SimpleImputer(strategy="median")),

        ("model", RandomForestClassifier(

            n_estimators=RF_N_ESTIMATORS,

            max_depth=RF_MAX_DEPTH,

            max_features=RF_MAX_FEATURES,

            min_samples_leaf=RF_MIN_SAMPLES_LEAF,

            class_weight=CLASS_WEIGHT_CHOICE,

            criterion=RF_CRITERION,

            random_state=RANDOM_STATE,

            n_jobs=-1,

        )),

    ])



# ============================================================

# 9. TRAIN FINAL RF MODEL ON ALL MODEL_DF

# This model is used for event-level predictions in the plot.

# ============================================================



final_plot_model = build_rf_model()



final_plot_model.fit(

    X_all,

    y_all_final,

)



# In-sample diagnostic only.

# This is not unbiased validation, but it helps verify the model behavior.

y_all_pred = final_plot_model.predict(X_all)



in_sample_metrics = simple_extreme_score(

    y_true=y_all_final,

    y_pred=y_all_pred,

    beta=1.0,

)



in_sample_cm_df, in_sample_cm_norm_df = make_confusion_tables(

    y_true=y_all_final,

    y_pred=y_all_pred,

)



print("\n" + "=" * 120)

print("RF MODEL TRAINED ON ALL model_df — IN-SAMPLE DIAGNOSTIC")

print("=" * 120)

print("Rows:", len(X_all))

print("Features:", SELECTED_FEATURES)

print("Target:", TARGET_COL)

print("Class weight:", CLASS_WEIGHT_CHOICE)



print("\nIn-sample classification report:")

print(

    classification_report(

        y_all_final,

        y_all_pred,

        labels=LABELS,

        zero_division=0,

    )

)



print("\nIn-sample confusion matrix:")

display(in_sample_cm_df)



print("\nIn-sample normalized confusion matrix:")

display(in_sample_cm_norm_df)



print("\nIn-sample metrics:")

display(pd.DataFrame([in_sample_metrics]))



# ============================================================

# 12. CREATE RF PREDICTIONS ON event_agg_df

# ============================================================



event_pred_df = event_agg_df.copy()



if "target_date" in event_pred_df.columns:

    event_pred_df["target_date"] = pd.to_datetime(

        event_pred_df["target_date"],

        errors="coerce",

    ).dt.normalize()



if "event_id" not in event_pred_df.columns:

    raise ValueError("event_agg_df must contain event_id.")



event_pred_df["event_id"] = pd.to_numeric(

    event_pred_df["event_id"],

    errors="coerce",

)



event_pred_df = event_pred_df.dropna(

    subset=["event_id"]

).copy()



event_pred_df["event_id"] = event_pred_df["event_id"].astype(int)



missing_plot_features = [

    col for col in SELECTED_FEATURES

    if col not in event_pred_df.columns

]



if missing_plot_features:

    raise ValueError(

        "Missing selected features in event_agg_df for plotting predictions:\n"

        f"{missing_plot_features}"

    )



for col in SELECTED_FEATURES:

    event_pred_df[col] = pd.to_numeric(

        event_pred_df[col],

        errors="coerce",

    )



X_events = event_pred_df[SELECTED_FEATURES].replace(

    [np.inf, -np.inf],

    np.nan,

)



rf_pred = final_plot_model.predict(X_events)



# Standard prediction columns

event_pred_df["RF_pred_selected_target"] = rf_pred



if TARGET_COL == "Y_hat":

    event_pred_df["RF_pred_Y_hat"] = rf_pred

    event_pred_df["RF_pred_Y_hat_at_p_t_plus_2"] = np.nan

else:

    event_pred_df["RF_pred_Y_hat_at_p_t_plus_2"] = rf_pred

    event_pred_df["RF_pred_Y_hat"] = np.nan



print("\nRF prediction counts on event_agg_df:")

display(

    event_pred_df["RF_pred_selected_target"]

    .value_counts(dropna=False)

    .sort_index()

    .rename_axis("RF_pred_selected_target")

    .reset_index(name="events")

)





# ============================================================

# 13. PREPARE ROW-LEVEL event_result_df FOR PLOT

# ============================================================



plot_df = event_result_df.copy()



if "time" not in plot_df.columns and "created_at" in plot_df.columns:

    plot_df = plot_df.rename(columns={"created_at": "time"})



if "time" not in plot_df.columns:

    raise ValueError("event_result_df must contain 'time' or 'created_at'.")



if Y_COL_IN_EVENT_RESULT_DF not in plot_df.columns:

    raise ValueError(

        f"event_result_df must contain column '{Y_COL_IN_EVENT_RESULT_DF}'."

    )



plot_df["time"] = pd.to_datetime(

    plot_df["time"],

    errors="coerce",

)



if "target_date" in plot_df.columns:

    plot_df["target_date"] = pd.to_datetime(

        plot_df["target_date"],

        errors="coerce",

    ).dt.normalize()

else:

    plot_df["target_date"] = plot_df["time"].dt.normalize()



if "event_id" not in plot_df.columns:

    raise ValueError("event_result_df must contain event_id.")



plot_df["event_id"] = pd.to_numeric(

    plot_df["event_id"],

    errors="coerce",

)



plot_df["Y_from_event_result"] = pd.to_numeric(

    plot_df[Y_COL_IN_EVENT_RESULT_DF],

    errors="coerce",

)





# ============================================================

# 14. MERGE RF EVENT-LEVEL PREDICTIONS INTO plot_df

# ============================================================



merge_keys = ["event_id"]



if "target_date" in event_pred_df.columns and "target_date" in plot_df.columns:

    merge_keys = ["event_id", "target_date"]



extra_cols = [

    "RF_pred_selected_target",

    "RF_pred_Y_hat",

    "RF_pred_Y_hat_at_p_t_plus_2",

]



extra_cols = [

    col for col in extra_cols

    if col in event_pred_df.columns

]



event_pred_small = (

    event_pred_df[

        merge_keys + extra_cols

    ]

    .drop_duplicates(subset=merge_keys)

    .copy()

)



for col in extra_cols:

    if col in plot_df.columns:

        plot_df = plot_df.drop(columns=[col])



plot_df = plot_df.merge(

    event_pred_small,

    on=merge_keys,

    how="left",

)





# ============================================================

# 15. COLUMN NAME COMPATIBILITY

# ============================================================



if "diff_q_low_2h" in plot_df.columns and "diff_q05_2h" not in plot_df.columns:

    plot_df["diff_q05_2h"] = plot_df["diff_q_low_2h"]



if "diff_q_high_2h" in plot_df.columns and "diff_q95_2h" not in plot_df.columns:

    plot_df["diff_q95_2h"] = plot_df["diff_q_high_2h"]



if "vwap_slope_q_low_2h" in plot_df.columns and "vwap_slope_q05_2h" not in plot_df.columns:

    plot_df["vwap_slope_q05_2h"] = plot_df["vwap_slope_q_low_2h"]



if "vwap_slope_q_high_2h" in plot_df.columns and "vwap_slope_q95_2h" not in plot_df.columns:

    plot_df["vwap_slope_q95_2h"] = plot_df["vwap_slope_q_high_2h"]





# ============================================================

# 16. NUMERIC / BOOLEAN CLEANUP

# ============================================================



numeric_cols = [

    "price_1m",

    "qty_sum",

    "qty_sum_q95_2h",



    "diff",

    "diff_q05_2h",

    "diff_q95_2h",



    "z_score",



    "vwap_slope_1m",

    "vwap_slope_q05_2h",

    "vwap_slope_q95_2h",



    "event_distance_minutes",



    "Y_from_event_result",



    "RF_pred_selected_target",

    "RF_pred_Y_hat",

    "RF_pred_Y_hat_at_p_t_plus_2",

]



for col in numeric_cols:

    if col not in plot_df.columns:

        plot_df[col] = np.nan



    plot_df[col] = pd.to_numeric(

        plot_df[col],

        errors="coerce",

    )



bool_cols = [

    "vol_outlier",



    "diff_outlier",

    "diff_outlier_low",

    "diff_outlier_high",



    "z_outlier",

    "z_outlier_low",

    "z_outlier_high",



    "vwap_slope_outlier",

    "vwap_slope_outlier_low",

    "vwap_slope_outlier_high",



    "move_outlier",



    "event_area",

    "event_volume_point",

    "event_confirm_point",

]



for col in bool_cols:

    if col in plot_df.columns:

        plot_df[col] = plot_df[col].fillna(False).astype(bool)

    else:

        plot_df[col] = False



datetime_cols = [

    "event_start",

    "event_end",

    "event_volume_time",

    "event_confirm_time",

]



for col in datetime_cols:

    if col not in plot_df.columns:

        plot_df[col] = pd.NaT



    plot_df[col] = pd.to_datetime(

        plot_df[col],

        errors="coerce",

    )



text_cols = [

    "event_relation",

]



for col in text_cols:

    if col not in plot_df.columns:

        plot_df[col] = np.nan





# ============================================================

# 17. SELECT DAY

# ============================================================



selected_date = pd.Timestamp(DAY_X).normalize()



day_df = plot_df[

    plot_df["target_date"] == selected_date

].copy()



day_df = day_df.sort_values("time").reset_index(drop=True)



if day_df.empty:

    raise ValueError(f"No rows found for DAY_X={DAY_X}")



x_min = day_df["time"].min()

x_max = day_df["time"].max()



print("=" * 100)

print("SELECTED DAY")

print("=" * 100)

print("DAY_X:", DAY_X)

print("Rows:", len(day_df))

print("Time range:", x_min, "until", x_max)

print("Events:", day_df["event_id"].nunique(dropna=True))



print("\nY counts from event_result_df:")

display(

    day_df["Y_from_event_result"]

    .value_counts(dropna=False)

    .sort_index()

    .rename_axis("Y_from_event_result")

    .reset_index(name="rows")

)



print("\nRF prediction counts on selected day:")

display(

    day_df["RF_pred_selected_target"]

    .value_counts(dropna=False)

    .sort_index()

    .rename_axis("RF_pred_selected_target")

    .reset_index(name="rows")

)





# ============================================================

# 18. POINT DATAFRAMES

# ============================================================



vol_points_df = day_df[day_df["event_volume_point"]].copy()

confirm_points_df = day_df[day_df["event_confirm_point"]].copy()



diff_points_df = day_df[day_df["diff_outlier"]].copy()

z_points_df = day_df[day_df["z_outlier"]].copy()

vwap_slope_points_df = day_df[day_df["vwap_slope_outlier"]].copy()



event_rows_df = day_df[day_df["event_area"]].copy()





# ============================================================

# 19. DAY EVENT SUMMARY FOR RF LABELS

# ============================================================



if not event_rows_df.empty:



    agg_dict = {

        "event_start": ("event_start", "first"),

        "event_end": ("event_end", "first"),

        "event_volume_time": ("event_volume_time", "first"),

        "event_confirm_time": ("event_confirm_time", "first"),

        "event_distance_minutes": ("event_distance_minutes", "first"),

        "event_relation": ("event_relation", "first"),

        "rows_in_area": ("time", "size"),



        "start_price": ("price_1m", "first"),

        "end_price": ("price_1m", "last"),

        "max_price": ("price_1m", "max"),

        "min_price": ("price_1m", "min"),



        "max_qty_sum": ("qty_sum", "max"),



        "max_diff": ("diff", "max"),

        "min_diff": ("diff", "min"),



        "max_z_score": ("z_score", "max"),

        "min_z_score": ("z_score", "min"),



        "max_vwap_slope": ("vwap_slope_1m", "max"),

        "min_vwap_slope": ("vwap_slope_1m", "min"),



        "RF_pred_selected_target": ("RF_pred_selected_target", "first"),

        "RF_pred_Y_hat": ("RF_pred_Y_hat", "first"),

        "RF_pred_Y_hat_at_p_t_plus_2": ("RF_pred_Y_hat_at_p_t_plus_2", "first"),

    }



    day_event_summary = (

        event_rows_df

        .dropna(subset=["event_id"])

        .groupby("event_id")

        .agg(**agg_dict)

        .reset_index()

    )



    day_event_summary["price_change_pct"] = (

        day_event_summary["end_price"] /

        day_event_summary["start_price"] - 1

    ) * 100



else:

    day_event_summary = pd.DataFrame()



print("\nDay event summary with RF prediction:")

display(day_event_summary)





# ============================================================

# 20. LABEL HELPERS

# ============================================================



y_label_values = [-2, -1, 0, 1, 2]



y_marker_style = {

    -2: {"symbol": "triangle-down", "size": 11},

    -1: {"symbol": "triangle-down-open", "size": 10},

     0: {"symbol": "circle", "size": 8},

     1: {"symbol": "triangle-up-open", "size": 10},

     2: {"symbol": "triangle-up", "size": 11},

}



rf_marker_style = {

    -2: {"symbol": "triangle-down-open", "size": 15},

    -1: {"symbol": "triangle-down-open", "size": 12},

     0: {"symbol": "circle-open", "size": 10},

     1: {"symbol": "triangle-up-open", "size": 12},

     2: {"symbol": "triangle-up-open", "size": 15},

}





def add_y_markers_to_price_chart(

    fig,

    day_df,

    y_col="Y_from_event_result",

):

    """

    Adds Y markers on price_1m chart.

    The legend shows:

        Y=-2, Y=-1, Y=0, Y=1, Y=2



    No Y text is printed on the chart.

    """



    tmp_all = day_df.copy()



    if y_col not in tmp_all.columns:

        print(f"Missing Y column: {y_col}")

        return fig



    tmp_all[y_col] = pd.to_numeric(

        tmp_all[y_col],

        errors="coerce",

    )



    tmp_all = tmp_all.dropna(

        subset=["time", "price_1m", y_col]

    ).copy()



    if tmp_all.empty:

        print("No Y values found.")

        return fig



    tmp_all[y_col] = tmp_all[y_col].astype(int)



    for y_value in y_label_values:



        tmp = tmp_all[

            tmp_all[y_col] == y_value

        ].copy()



        if tmp.empty:

            continue



        style = y_marker_style[y_value]



        custom_cols = [

            "time",

            "price_1m",

            y_col,

            "event_id",

            "RF_pred_selected_target",

            "RF_pred_Y_hat",

            "RF_pred_Y_hat_at_p_t_plus_2",

        ]



        customdata = make_customdata_object(tmp, custom_cols)



        fig.add_trace(

            go.Scatter(

                x=tmp["time"],

                y=tmp["price_1m"],

                mode="markers",

                name=f"Y={y_value}",

                marker=dict(

                    size=style["size"],

                    symbol=style["symbol"],

                    line=dict(width=1, color="black"),

                ),

                customdata=customdata,

                hovertemplate=(

                    "Time=%{customdata[0]}<br>"

                    "price_1m=%{customdata[1]}<br>"

                    f"{y_col}=%{{customdata[2]}}<br>"

                    "event_id=%{customdata[3]}<br>"

                    "RF_pred_selected_target=%{customdata[4]}<br>"

                    "RF_pred_Y_hat=%{customdata[5]}<br>"

                    "RF_pred_Y_hat_at_p_t_plus_2=%{customdata[6]}<br>"

                    "<extra></extra>"

                ),

            ),

            row=1,

            col=1,

        )



    return fig





def add_rf_labels_to_price_chart(

    fig,

    event_summary_df,

    rf_label_col="RF_pred_selected_target",

):

    """

    Adds RF prediction text labels:

        RF=-2 / RF=-1 / RF=0 / RF=1 / RF=2

    """



    if event_summary_df.empty:

        return fig



    if rf_label_col not in event_summary_df.columns:

        print(f"Missing RF prediction column: {rf_label_col}")

        return fig



    tmp_all = event_summary_df.copy()



    tmp_all[rf_label_col] = pd.to_numeric(

        tmp_all[rf_label_col],

        errors="coerce",

    )



    tmp_all = tmp_all.dropna(

        subset=[

            "event_start",

            "event_end",

            "end_price",

            rf_label_col,

        ]

    ).copy()



    if tmp_all.empty:

        return fig



    tmp_all[rf_label_col] = tmp_all[rf_label_col].astype(int)



    tmp_all["label_time"] = (

        pd.to_datetime(tmp_all["event_start"]) +

        (

            pd.to_datetime(tmp_all["event_end"]) -

            pd.to_datetime(tmp_all["event_start"])

        ) / 2

    )



    price_range = (

        event_summary_df["max_price"].max()

        - event_summary_df["min_price"].min()

    )



    if pd.isna(price_range) or price_range == 0:

        price_range = 1



    tmp_all["rf_label_price"] = np.where(

        tmp_all[rf_label_col] < 0,

        tmp_all["end_price"] - 0.040 * price_range,

        tmp_all["end_price"] + 0.040 * price_range,

    )



    tmp_all["text_position"] = np.where(

        tmp_all[rf_label_col] < 0,

        "bottom center",

        "top center",

    )



    for rf_value in y_label_values:



        tmp = tmp_all[

            tmp_all[rf_label_col] == rf_value

        ].copy()



        if tmp.empty:

            continue



        style = rf_marker_style[rf_value]



        custom_cols = [

            "event_id",

            rf_label_col,

            "event_start",

            "event_end",

            "event_distance_minutes",

            "price_change_pct",

        ]



        customdata = make_customdata_object(tmp, custom_cols)



        fig.add_trace(

            go.Scatter(

                x=tmp["label_time"],

                y=tmp["rf_label_price"],

                mode="markers+text",

                text=[f"RF={rf_value}"] * len(tmp),

                textposition=tmp["text_position"].iloc[0],

                name=f"RF={rf_value}",

                marker=dict(

                    size=style["size"],

                    symbol=style["symbol"],

                    line=dict(width=1, color="black"),

                ),

                customdata=customdata,

                hovertemplate=(

                    "event_id=%{customdata[0]}<br>"

                    f"{rf_label_col}=%{{customdata[1]}}<br>"

                    "event_start=%{customdata[2]}<br>"

                    "event_end=%{customdata[3]}<br>"

                    "distance_min=%{customdata[4]}<br>"

                    "price_change_pct=%{customdata[5]}<br>"

                    "<extra></extra>"

                ),

            ),

            row=1,

            col=1,

        )



    return fig





# ============================================================

# 21. CREATE SUBPLOTS

# ============================================================



fig = make_subplots(

    rows=5,

    cols=1,

    shared_xaxes=True,

    vertical_spacing=0.04,

    row_heights=[0.38, 0.18, 0.15, 0.14, 0.15],

    subplot_titles=[

        "price_1m with Y markers and RF prediction",

        "qty_sum volume",

        "diff with rolling q05/q95",

        "z_score with fixed thresholds -2 and 2",

        "vwap_slope_1m with rolling q05/q95",

    ],

)





# ============================================================

# ROW 1: PRICE

# ============================================================



customdata_price = make_customdata_object(

    day_df,

    [

        "time",

        "price_1m",

        "Y_from_event_result",

        "event_id",

        "RF_pred_selected_target",

        "RF_pred_Y_hat",

        "RF_pred_Y_hat_at_p_t_plus_2",

    ],

)



fig.add_trace(

    go.Scatter(

        x=day_df["time"],

        y=day_df["price_1m"],

        mode="lines",

        name="price_1m",

        line=dict(width=2),

        customdata=customdata_price,

        hovertemplate=(

            "Time=%{customdata[0]}<br>"

            "price_1m=%{customdata[1]}<br>"

            "Y_from_event_result=%{customdata[2]}<br>"

            "event_id=%{customdata[3]}<br>"

            "RF_pred_selected_target=%{customdata[4]}<br>"

            "RF_pred_Y_hat=%{customdata[5]}<br>"

            "RF_pred_Y_hat_at_p_t_plus_2=%{customdata[6]}<br>"

            "<extra></extra>"

        ),

    ),

    row=1,

    col=1,

)





# ============================================================

# Y MARKERS ONLY ON PRICE CHART

# ============================================================



if SHOW_Y_MARKERS_ON_PRICE_CHART:



    fig = add_y_markers_to_price_chart(

        fig=fig,

        day_df=day_df,

        y_col="Y_from_event_result",

    )





# ============================================================

# EVENT AREAS AS BACKGROUND RECTANGLES

# ============================================================



if SHOW_EVENT_AREAS and not day_event_summary.empty:



    for _, row in day_event_summary.iterrows():



        event_start = pd.to_datetime(row["event_start"])

        event_end = pd.to_datetime(row["event_end"])



        if pd.isna(event_start) or pd.isna(event_end):

            continue



        fig.add_vrect(

            x0=event_start,

            x1=event_end,

            fillcolor="rgba(255, 165, 0, 0.18)",

            opacity=0.45,

            line_width=1,

            line_color="orange",

            layer="below",

            row=1,

            col=1,

        )





# ============================================================

# ROW 1: VOLUME POINTS

# ============================================================



if SHOW_VOLUME_POINTS and not vol_points_df.empty:



    custom_cols = [

        "qty_sum",

        "qty_sum_q95_2h",

        "event_id",

        "event_distance_minutes",

        "Y_from_event_result",

        "RF_pred_selected_target",

        "RF_pred_Y_hat",

        "RF_pred_Y_hat_at_p_t_plus_2",

    ]



    customdata = make_customdata_object(

        vol_points_df,

        custom_cols,

    )



    fig.add_trace(

        go.Scatter(

            x=vol_points_df["time"],

            y=vol_points_df["price_1m"],

            mode="markers",

            name="Volume point",

            marker=dict(

                size=15,

                symbol="star",

                color="orange",

                line=dict(width=1, color="black"),

            ),

            customdata=customdata,

            hovertemplate=(

                "Time=%{x}<br>"

                "price_1m=%{y}<br>"

                "qty_sum=%{customdata[0]}<br>"

                "qty_q95_2h=%{customdata[1]}<br>"

                "event_id=%{customdata[2]}<br>"

                "distance_min=%{customdata[3]}<br>"

                "Y_from_event_result=%{customdata[4]}<br>"

                "RF_pred_selected_target=%{customdata[5]}<br>"

                "RF_pred_Y_hat=%{customdata[6]}<br>"

                "RF_pred_Y_hat_at_p_t_plus_2=%{customdata[7]}<br>"

                "<extra></extra>"

            ),

        ),

        row=1,

        col=1,

    )





# ============================================================

# ROW 1: CONFIRM POINTS

# ============================================================



if SHOW_CONFIRM_POINTS and not confirm_points_df.empty:



    custom_cols = [

        "diff",

        "diff_q05_2h",

        "diff_q95_2h",

        "z_score",

        "vwap_slope_1m",

        "vwap_slope_q05_2h",

        "vwap_slope_q95_2h",

        "event_id",

        "Y_from_event_result",

        "RF_pred_selected_target",

        "RF_pred_Y_hat",

        "RF_pred_Y_hat_at_p_t_plus_2",

    ]



    customdata = make_customdata_object(

        confirm_points_df,

        custom_cols,

    )



    fig.add_trace(

        go.Scatter(

            x=confirm_points_df["time"],

            y=confirm_points_df["price_1m"],

            mode="markers",

            name="Diff/z/vwap confirm point",

            marker=dict(

                size=13,

                symbol="diamond",

                color="purple",

                line=dict(width=1, color="black"),

            ),

            customdata=customdata,

            hovertemplate=(

                "Time=%{x}<br>"

                "price_1m=%{y}<br>"

                "diff=%{customdata[0]}<br>"

                "diff_q05_2h=%{customdata[1]}<br>"

                "diff_q95_2h=%{customdata[2]}<br>"

                "z_score=%{customdata[3]}<br>"

                "vwap_slope_1m=%{customdata[4]}<br>"

                "vwap_slope_q05_2h=%{customdata[5]}<br>"

                "vwap_slope_q95_2h=%{customdata[6]}<br>"

                "event_id=%{customdata[7]}<br>"

                "Y_from_event_result=%{customdata[8]}<br>"

                "RF_pred_selected_target=%{customdata[9]}<br>"

                "RF_pred_Y_hat=%{customdata[10]}<br>"

                "RF_pred_Y_hat_at_p_t_plus_2=%{customdata[11]}<br>"

                "<extra></extra>"

            ),

        ),

        row=1,

        col=1,

    )





# ============================================================

# RF PREDICTION LABELS ONLY ON PRICE CHART

# ============================================================



if SHOW_RF_LABELS_ON_PRICE_CHART:



    fig = add_rf_labels_to_price_chart(

        fig=fig,

        event_summary_df=day_event_summary,

        rf_label_col=RF_LABEL_COL,

    )





# ============================================================

# ROW 2: QTY SUM VOLUME

# ============================================================



fig.add_trace(

    go.Bar(

        x=day_df["time"],

        y=day_df["qty_sum"],

        name="qty_sum",

        hovertemplate=(

            "Time=%{x}<br>"

            "qty_sum=%{y}<br>"

            "<extra></extra>"

        ),

    ),

    row=2,

    col=1,

)



fig.add_trace(

    go.Scatter(

        x=day_df["time"],

        y=day_df["qty_sum_q95_2h"],

        mode="lines",

        name="qty_sum rolling 2H q95",

        line=dict(width=2, dash="dash"),

        hovertemplate=(

            "Time=%{x}<br>"

            "qty_sum_q95_2h=%{y}<br>"

            "<extra></extra>"

        ),

    ),

    row=2,

    col=1,

)





# ============================================================

# ROW 3: DIFF

# ============================================================



fig.add_trace(

    go.Scatter(

        x=day_df["time"],

        y=day_df["diff"],

        mode="lines",

        name="diff",

        line=dict(width=2),

        hovertemplate=(

            "Time=%{x}<br>"

            "diff=%{y}<br>"

            "<extra></extra>"

        ),

    ),

    row=3,

    col=1,

)



fig.add_trace(

    go.Scatter(

        x=day_df["time"],

        y=day_df["diff_q95_2h"],

        mode="lines",

        name="diff rolling 2H q95",

        line=dict(width=2, dash="dash"),

        hovertemplate=(

            "Time=%{x}<br>"

            "diff_q95_2h=%{y}<br>"

            "<extra></extra>"

        ),

    ),

    row=3,

    col=1,

)



fig.add_trace(

    go.Scatter(

        x=day_df["time"],

        y=day_df["diff_q05_2h"],

        mode="lines",

        name="diff rolling 2H q05",

        line=dict(width=2, dash="dash"),

        hovertemplate=(

            "Time=%{x}<br>"

            "diff_q05_2h=%{y}<br>"

            "<extra></extra>"

        ),

    ),

    row=3,

    col=1,

)



if SHOW_MOVE_OUTLIERS and not diff_points_df.empty:



    fig.add_trace(

        go.Scatter(

            x=diff_points_df["time"],

            y=diff_points_df["diff"],

            mode="markers",

            name="diff outlier",

            marker=dict(

                size=9,

                symbol="circle",

                color="red",

                line=dict(width=1, color="black"),

            ),

            hovertemplate=(

                "Time=%{x}<br>"

                "diff=%{y}<br>"

                "<extra></extra>"

            ),

        ),

        row=3,

        col=1,

    )





# ============================================================

# ROW 4: Z SCORE

# ============================================================



fig.add_trace(

    go.Scatter(

        x=day_df["time"],

        y=day_df["z_score"],

        mode="lines",

        name="z_score",

        line=dict(width=2),

        hovertemplate=(

            "Time=%{x}<br>"

            "z_score=%{y}<br>"

            "<extra></extra>"

        ),

    ),

    row=4,

    col=1,

)



fig.add_hline(

    y=2,

    line_dash="dash",

    line_width=2,

    annotation_text="z = 2",

    row=4,

    col=1,

)



fig.add_hline(

    y=-2,

    line_dash="dash",

    line_width=2,

    annotation_text="z = -2",

    row=4,

    col=1,

)



if SHOW_MOVE_OUTLIERS and not z_points_df.empty:



    fig.add_trace(

        go.Scatter(

            x=z_points_df["time"],

            y=z_points_df["z_score"],

            mode="markers",

            name="z_score outlier",

            marker=dict(

                size=9,

                symbol="circle",

                color="blue",

                line=dict(width=1, color="black"),

            ),

            hovertemplate=(

                "Time=%{x}<br>"

                "z_score=%{y}<br>"

                "<extra></extra>"

            ),

        ),

        row=4,

        col=1,

    )





# ============================================================

# ROW 5: VWAP SLOPE

# ============================================================



fig.add_trace(

    go.Scatter(

        x=day_df["time"],

        y=day_df["vwap_slope_1m"],

        mode="lines",

        name="vwap_slope_1m",

        line=dict(width=2),

        hovertemplate=(

            "Time=%{x}<br>"

            "vwap_slope_1m=%{y}<br>"

            "<extra></extra>"

        ),

    ),

    row=5,

    col=1,

)



fig.add_trace(

    go.Scatter(

        x=day_df["time"],

        y=day_df["vwap_slope_q95_2h"],

        mode="lines",

        name="vwap_slope rolling 2H q95",

        line=dict(width=2, dash="dash"),

        hovertemplate=(

            "Time=%{x}<br>"

            "vwap_slope_q95_2h=%{y}<br>"

            "<extra></extra>"

        ),

    ),

    row=5,

    col=1,

)



fig.add_trace(

    go.Scatter(

        x=day_df["time"],

        y=day_df["vwap_slope_q05_2h"],

        mode="lines",

        name="vwap_slope rolling 2H q05",

        line=dict(width=2, dash="dash"),

        hovertemplate=(

            "Time=%{x}<br>"

            "vwap_slope_q05_2h=%{y}<br>"

            "<extra></extra>"

        ),

    ),

    row=5,

    col=1,

)



if SHOW_MOVE_OUTLIERS and not vwap_slope_points_df.empty:



    fig.add_trace(

        go.Scatter(

            x=vwap_slope_points_df["time"],

            y=vwap_slope_points_df["vwap_slope_1m"],

            mode="markers",

            name="vwap_slope outlier",

            marker=dict(

                size=9,

                symbol="circle",

                color="green",

                line=dict(width=1, color="black"),

            ),

            hovertemplate=(

                "Time=%{x}<br>"

                "vwap_slope_1m=%{y}<br>"

                "<extra></extra>"

            ),

        ),

        row=5,

        col=1,

    )





# ============================================================

# 22. LAYOUT

# ============================================================



fig.update_layout(

    title=(

        f"RF model target={TARGET_COL} | "

        f"RF labels={RF_LABEL_COL} | "

        f"{DAY_X} | {x_min.time()} - {x_max.time()}"

    ),

    template="plotly_white",

    height=1550,

    hovermode="closest",

    legend_title="Labels",

    bargap=0,

)



for r in [1, 2, 3, 4, 5]:

    fig.update_xaxes(

        tickformat="%H:%M",

        dtick=3600000,

        autorange=False,

        range=[x_min, x_max],

        row=r,

        col=1,

    )



fig.update_xaxes(

    title_text="time",

    rangeslider_visible=True,

    row=5,

    col=1,

)



fig.update_yaxes(title_text="price_1m", row=1, col=1)

fig.update_yaxes(title_text="qty_sum", row=2, col=1)

fig.update_yaxes(title_text="diff", row=3, col=1)

fig.update_yaxes(title_text="z_score", row=4, col=1)

fig.update_yaxes(title_text="vwap_slope_1m", row=5, col=1)



fig.show()





# ============================================================

# 23. SAVE HTML

# ============================================================



if SAVE_HTML:



    fig.write_html(

        str(HTML_OUTPUT_PATH),

        include_plotlyjs="cdn",

    )



    print("\n" + "=" * 120)

    print("HTML SAVED")

    print("=" * 120)

    print("Saved to:")

    print(HTML_OUTPUT_PATH)





# ============================================================

# 24. OBJECTS CREATED

# ============================================================



rf_plot_result = {

    "target_col": TARGET_COL,

    "selected_features": SELECTED_FEATURES,

    "class_weight": CLASS_WEIGHT_CHOICE,



    "model_df": model_df,



    "final_plot_model": final_plot_model,

    "in_sample_metrics": in_sample_metrics,

    "in_sample_confusion_matrix": in_sample_cm_df,

    "in_sample_confusion_matrix_norm": in_sample_cm_norm_df,



    "event_pred_df": event_pred_df,

    "plot_df": plot_df,

    "day_df": day_df,

    "day_event_summary": day_event_summary,



    "fig": fig,

    "html_output_path": HTML_OUTPUT_PATH if SAVE_HTML else None,

}



chunk_end_time = time.perf_counter()

chunk_runtime_seconds = chunk_end_time - chunk_start_time



print("\n" + "=" * 120)

print("RF TRAIN + PLOT CHUNK DONE — NO VALIDATION / TEST SPLIT")

print("=" * 120)

print(f"Runtime: {chunk_runtime_seconds:.2f} seconds")

print(f"Runtime: {chunk_runtime_seconds / 60:.2f} minutes")



print("\nObjects created:")

objects_created = [

    "model_df",

    "X_all",

    "y_all_final",

    "final_plot_model",

    "in_sample_metrics",

    "in_sample_cm_df",

    "in_sample_cm_norm_df",

    "event_pred_df",

    "plot_df",

    "day_df",

    "day_event_summary",

    "fig",

    "rf_plot_result",

]



for obj in objects_created:

    print(obj)

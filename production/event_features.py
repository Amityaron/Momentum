"""Historical event aggregation and nearest-price enrichment, with optional Y."""
import numpy as np
import pandas as pd

from production.outliers import OutlierSettings

TIME_COLUMNS = ["event_start", "event_end", "event_volume_time", "event_confirm_time", "p_t_requested_time", "p_t_actual_time", "p_t_plus_2_requested_time", "p_t_plus_2_actual_time", "p_t_minus_2_requested_time", "p_t_minus_2_actual_time"]
EXPORT_COLUMNS = """security_key target_date event_id event_start event_end event_volume_time event_confirm_time event_distance_minutes event_relation rows_in_event_area price_min price_max qty_sum_min qty_sum_max vol_outlier_or diff_min diff_max diff_outlier_low_or diff_outlier_high_or diff_outlier_or vwap_slope_min vwap_slope_max vwap_slope_outlier_low_or vwap_slope_outlier_high_or vwap_slope_outlier_or z_score_min z_score_max z_outlier_low_or z_outlier_high_or z_outlier_or move_outlier_or deal_count_min deal_count_max event_area_max_seconds price_range qty_sum_range diff_range vwap_slope_range z_score_range Stage_time_A Stage_time_B Stage_time_W Stage_time_A_share_of_event Stage_time_B_share_of_event Stage_time_W_share_of_event dummy_A dummy_B dummy_W Stage_has_any_dummy Stage_dummy_count stage_dummy_outlier_or stage_dummy_signal_first move_outlier_reason_first diff1 diff99 vwap_slope1 vwap_slope99 z_score_L z_score_H Y_agg Y_hat p_t_requested_time p_t_actual_time p_t_price_1m p_t_plus_2_requested_time p_t_plus_2_actual_time p_t_plus_2_price_1m p_t_minus_2_requested_time p_t_minus_2_actual_time p_t_minus_2_price_1m pct_change_p_t_plus_2_vs_p_t pct_change_p_t_vs_p_t_minus_2 pct_change_p_t_plus_2_vs_p_t_minus_2""".split()


def bool_or(values: pd.Series) -> bool:
    return bool(values.fillna(False).astype(bool).any())


def dummy_or(values: pd.Series) -> int:
    return int(pd.to_numeric(values).fillna(0).astype(int).gt(0).any())


def aggregate_y(values: pd.Series):
    numeric = pd.to_numeric(values).dropna()
    labels = set(numeric.astype(int))
    if -2 in labels and 2 in labels:
        return 99
    if -2 in labels:
        return -2
    if 2 in labels:
        return 2
    mode = numeric.mode()
    return mode.iloc[0] if len(mode) else np.nan


def aggregate_event_areas(rows: pd.DataFrame) -> pd.DataFrame:
    area = rows.loc[rows["event_area"].eq(True)].copy()
    specs = {column: (column, "first") for column in ["event_start", "event_end", "event_volume_time", "event_confirm_time", "event_distance_minutes", "event_relation"]}
    specs["rows_in_event_area"] = ("time", "size")
    for prefix, column in (("price", "price_1m"), ("qty_sum", "qty_sum"), ("diff", "diff"), ("vwap_slope", "vwap_slope_1m"), ("z_score", "z_score")):
        for operation in ("min", "max"):
            specs[f"{prefix}_{operation}"] = (column, operation)
    for column in ["vol_outlier", "diff_outlier_low", "diff_outlier_high", "diff_outlier", "vwap_slope_outlier_low", "vwap_slope_outlier_high", "vwap_slope_outlier", "z_outlier_low", "z_outlier_high", "z_outlier", "move_outlier"]:
        specs[f"{column}_or"] = (column, bool_or)
    defaulted = []
    for letter in "ABW":
        for column, default, aggregation in ((f"Stage_time_{letter}", 0., "sum"), (f"dummy_{letter}", 0, dummy_or)):
            if column not in area:
                area[column] = default
                defaulted.append(column)
            values = pd.to_numeric(area[column])
            if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all() or values.lt(0).any():
                raise ValueError(f"Invalid event Stage feature: {column}")
            if column.startswith("dummy_") and not values.isin([0, 1]).all():
                raise ValueError(f"Event Stage dummy must be zero or one: {column}")
            specs[column] = (column, aggregation)
    if "Y" in area:
        specs["Y_agg"] = ("Y", aggregate_y)
    for column, output, operation in (("stage_dummy_outlier", "stage_dummy_outlier_or", bool_or), ("stage_dummy_signal", "stage_dummy_signal_first", "first"), ("move_outlier_reason", "move_outlier_reason_first", "first")):
        if column in area:
            specs[output] = (column, operation)
    count = "deals_count" if "deals_count" in area else "deal_count" if "deal_count" in area else None
    if count is not None:
        specs["deal_count_min"], specs["deal_count_max"] = (count, "min"), (count, "max")
    result = area.groupby(["security_key", "target_date", "event_id"], as_index=False).agg(**specs)
    for letter in "ABW":
        result[f"dummy_{letter}"] = result[f"dummy_{letter}"].astype(int)
        result[f"Stage_time_{letter}"] = pd.to_numeric(result[f"Stage_time_{letter}"]).fillna(0.)
    result["Stage_has_any_dummy"] = result[[f"dummy_{letter}" for letter in "ABW"]].eq(1).any(axis=1).astype(int)
    result["Stage_dummy_count"] = result[[f"dummy_{letter}" for letter in "ABW"]].sum(axis=1)
    result["event_area_max_seconds"] = result["rows_in_event_area"] * 60
    for letter in "ABW":
        result[f"Stage_time_{letter}_share_of_event"] = np.where(result["event_area_max_seconds"] > 0, result[f"Stage_time_{letter}"] / result["event_area_max_seconds"], np.nan)
    for prefix in ("price", "qty_sum", "diff", "vwap_slope", "z_score"):
        result[f"{prefix}_range"] = result[f"{prefix}_max"] - result[f"{prefix}_min"]
    for output, flag, value in (("diff1", "diff_outlier_low_or", "diff_min"), ("diff99", "diff_outlier_high_or", "diff_max"), ("vwap_slope1", "vwap_slope_outlier_low_or", "vwap_slope_min"), ("vwap_slope99", "vwap_slope_outlier_high_or", "vwap_slope_max"), ("z_score_L", "z_outlier_low_or", "z_score_min"), ("z_score_H", "z_outlier_high_or", "z_score_max")):
        result[output] = np.where(result[flag], result[value], np.nan)
    if "Y_agg" in result:
        result["Y_hat"] = result["Y_agg"].map({-2: -2, -1: 0, 0: 0, 1: 0, 2: 2, 99: 99})
    # Empty filtered datasets still need usable timestamp columns for enrichment.
    for column in TIME_COLUMNS[:4]:
        result[column] = pd.to_datetime(result[column])
    result.attrs["defaulted_stage_columns"] = defaulted
    return result


def enrich_event_prices(events: pd.DataFrame, rows: pd.DataFrame, settings: OutlierSettings) -> pd.DataFrame:
    result = events.sort_values(["target_date", "event_confirm_time", "event_id"]).reset_index(drop=True).copy()
    for label, offset in (("p_t", 0), ("p_t_plus_2", settings.price_offset_minutes), ("p_t_minus_2", -settings.price_offset_minutes)):
        requested, actual, price = f"{label}_requested_time", f"{label}_actual_time", f"{label}_price_1m"
        result[requested] = result["event_confirm_time"] + pd.Timedelta(minutes=offset)
        parts = []
        for date, group in result.groupby("target_date", sort=True):
            right = rows.loc[rows["target_date"].eq(date), ["time", "price_1m"]].sort_values("time").reset_index(drop=True)
            merged = pd.merge_asof(group.sort_values(requested).reset_index(drop=True), right, left_on=requested, right_on="time", direction="nearest", tolerance=pd.Timedelta(minutes=settings.price_tolerance_minutes))
            parts.append(merged.rename(columns={"time": actual, "price_1m": price}))
        if parts:
            result = pd.concat(parts, ignore_index=True).sort_values(["target_date", "event_confirm_time", "event_id"]).reset_index(drop=True)
        else:
            result[actual], result[price] = pd.Series(dtype="datetime64[ns]"), pd.Series(dtype=float)
    for output, numerator, denominator in (("pct_change_p_t_plus_2_vs_p_t", "p_t_plus_2_price_1m", "p_t_price_1m"), ("pct_change_p_t_plus_2_vs_p_t_minus_2", "p_t_plus_2_price_1m", "p_t_minus_2_price_1m"), ("pct_change_p_t_vs_p_t_minus_2", "p_t_price_1m", "p_t_minus_2_price_1m")):
        result[output] = np.where(result[denominator].notna() & result[numerator].notna() & result[denominator].ne(0), (result[numerator] / result[denominator] - 1) * 100, np.nan)
    return result[[column for column in EXPORT_COLUMNS if column in result]]


def event_availability_audit(events: pd.DataFrame, settings: OutlierSettings) -> pd.DataFrame:
    result = events[["security_key", "target_date", "event_id", "event_volume_time", "event_confirm_time"]].copy()
    one = pd.Timedelta(minutes=1)
    result["volume_bar_close"] = result["event_volume_time"] + one
    result["confirmation_bar_close"] = result["event_confirm_time"] + one
    result["full_search_horizon_bar_close"] = result["event_volume_time"] + pd.Timedelta(minutes=settings.lookforward_minutes + 1)
    result["latest_price_bar_close"] = events[["p_t_actual_time", "p_t_plus_2_actual_time", "p_t_minus_2_actual_time"]].max(axis=1) + one
    # This is a conservative full-horizon checkpoint, not the earliest possible
    # decision time. A backward winner can sometimes be resolved sooner.
    result["conservative_full_horizon_checkpoint"] = result[["volume_bar_close", "confirmation_bar_close", "full_search_horizon_bar_close", "latest_price_bar_close"]].max(axis=1)
    result["known_at_status"] = "UNVERIFIED_SOURCE_AND_FULL_DATASET_Z_SCORE"
    result["live_ready"] = False
    return result

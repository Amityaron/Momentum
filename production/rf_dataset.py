"""Event identities, selected features and offline RF targets, without file I/O."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

LABELS = [-2, 0, 2]
KEYS = ["security_key", "target_date", "event_id"]
TARGET = "Y_hat_at_p_t_plus_2"
FORBIDDEN_FEATURES = {"Y", "Y_agg", "Y_hat", TARGET, "RF_prediction", "RF_pred_selected_target"}


@dataclass(frozen=True)
class RFSettings:
    features: tuple[str, ...] = ("diff1", "vwap_slope1", "Stage_time_B", "dummy_A")
    target: str = TARGET
    forward_minutes: int = 2
    target_tolerance_minutes: int = 1
    class_weight: object = None
    n_estimators: int = 1500
    max_features: object = None
    max_depth: int | None = None
    min_samples_leaf: int = 1
    criterion: str = "entropy"
    random_state: int = 42
    n_jobs: int = -1

    def __post_init__(self):
        if not self.features or len(set(self.features)) != len(self.features) or any(not isinstance(name, str) or not name for name in self.features):
            raise ValueError("Features must be nonempty unique column names")
        if set(self.features) & FORBIDDEN_FEATURES or any(name.startswith("RF_") for name in self.features):
            raise ValueError("Targets and predictions cannot be selected as features")
        if self.target not in (TARGET, "Y_hat"):
            raise ValueError("Unsupported RF target")
        for value in (self.forward_minutes, self.target_tolerance_minutes, self.n_estimators, self.min_samples_leaf):
            if type(value) is not int or value < 1:
                raise ValueError("RF horizons and sample/tree counts must be positive integers")
        if self.max_depth is not None and (type(self.max_depth) is not int or self.max_depth < 1):
            raise ValueError("max_depth must be a positive integer or null")
        if self.class_weight is not None and not isinstance(self.class_weight, dict) and self.class_weight not in ("balanced", "balanced_subsample"):
            raise ValueError("Unsupported class weights")
        if isinstance(self.class_weight, dict):
            if set(self.class_weight) != set(LABELS) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0 for v in self.class_weight.values()):
                raise ValueError("Class weights must specify positive finite weights for -2, 0 and 2")


def prepare_events(events: pd.DataFrame, security: str) -> pd.DataFrame:
    if missing := set(KEYS + ["event_start"]) - set(events):
        raise ValueError(f"Missing event columns: {sorted(missing)}")
    frame = events.copy()
    if not frame["security_key"].astype("string").eq(security).all():
        raise ValueError("Events must belong to the configured normalized security")
    for name in ("target_date", "event_start"):
        frame[name] = pd.to_datetime(frame[name], format="mixed", errors="raise")
        if frame[name].isna().any() or frame[name].dt.tz is not None:
            raise ValueError("Event dates must be valid timezone-naive timestamps")
    if not frame["target_date"].eq(frame["event_start"].dt.normalize()).all():
        raise ValueError("Event date disagrees with event_start")
    ids = pd.to_numeric(frame["event_id"], errors="raise")
    if not np.isfinite(ids).all() or ids.le(0).any() or ids.mod(1).ne(0).any():
        raise ValueError("Event IDs must be positive integers")
    frame["event_id"] = ids.astype("int64")
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate event identities")
    if any(name.startswith("RF_") for name in frame):
        raise ValueError("Input already contains RF predictions")
    return frame.sort_values(["target_date", "event_start", "event_id"], kind="stable").reset_index(drop=True)


def feature_matrix(events: pd.DataFrame, features: tuple[str, ...], *, training: bool = False) -> pd.DataFrame:
    if missing := set(features) - set(events):
        raise ValueError(f"Missing selected features: {sorted(missing)}")
    frame = events.loc[:, list(features)].apply(pd.to_numeric, errors="raise").astype(float)
    frame = frame.replace([np.inf, -np.inf], np.nan)
    if training and (empty := frame.columns[frame.isna().all()].tolist()):
        raise ValueError(f"Entirely missing training features: {empty}")
    return frame


def build_training_dataset(events: pd.DataFrame, minutes: pd.DataFrame | None, settings: RFSettings, security: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = prepare_events(events, security)
    if frame.empty:
        raise ValueError("No events selected for training")
    if settings.target == TARGET:
        if minutes is None or not {"time", "security_key", "Y"} <= set(minutes):
            raise ValueError("Forward target requires minute time, security_key and Y")
        right = minutes[["time", "security_key", "Y"]].copy()
        if not right["security_key"].astype("string").eq(security).all():
            raise ValueError("Minute security differs from the configured security")
        right["time"] = pd.to_datetime(right["time"], format="mixed", errors="raise")
        if right["time"].dt.tz is not None or right["time"].isna().any() or right["time"].duplicated().any():
            raise ValueError("Minute timestamps must be unique, valid and timezone-naive")
        labels = pd.to_numeric(right["Y"], errors="raise")
        if (labels.notna() & ~labels.isin([-2, -1, 0, 1, 2])).any():
            raise ValueError("Invalid original minute Y labels")
        right[settings.target] = labels.map({-2: -2, -1: 0, 0: 0, 1: 0, 2: 2})
        # Match the supplied script's usable minute rows, including valid prices.
        if "price_1m" not in minutes:
            raise ValueError("Forward target requires minute price_1m")
        prices = pd.to_numeric(minutes["price_1m"], errors="raise")
        if np.isinf(prices).any():
            raise ValueError("Infinite minute prices")
        right = right.loc[right[settings.target].notna() & prices.notna()].copy()
        right["target_date"] = right["time"].dt.normalize()
        right = right.rename(columns={"time": "rf_target_actual_time"})
        frame = frame.drop(columns=[settings.target], errors="ignore")
        frame["rf_target_requested_time"] = frame["event_start"] + pd.Timedelta(minutes=settings.forward_minutes)
        parts = []
        for date, day in frame.groupby("target_date", sort=True):
            source = right.loc[right["target_date"].eq(date), ["rf_target_actual_time", settings.target]].sort_values("rf_target_actual_time")
            matched = pd.merge_asof(day.sort_values("rf_target_requested_time"), source, left_on="rf_target_requested_time", right_on="rf_target_actual_time", direction="forward", tolerance=pd.Timedelta(minutes=settings.target_tolerance_minutes))
            parts.append(matched)
        frame = pd.concat(parts, ignore_index=True)
    elif "Y_hat" not in frame:
        if "Y" not in frame:
            raise ValueError("Event Y_hat target requires Y_hat or original Y")
        frame["Y_hat"] = pd.to_numeric(frame["Y"], errors="raise").map({-2: -2, -1: 0, 0: 0, 1: 0, 2: 2})
    values = pd.to_numeric(frame[settings.target], errors="raise")
    valid = values.isin(LABELS)
    rejected = frame.loc[~valid].copy()
    rejected["rejection_reason"] = np.where(values.loc[~valid].isna(), "missing_target", "target_outside_classes")
    accepted = frame.loc[valid].copy().reset_index(drop=True)
    if accepted.empty:
        raise ValueError("No valid target labels remain")
    accepted[settings.target] = accepted[settings.target].astype(int)
    feature_matrix(accepted, settings.features, training=True)
    return accepted, rejected

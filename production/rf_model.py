"""Random forest construction and fixed-model prediction, independent of I/O."""
from copy import copy
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from production.rf_dataset import LABELS, RFSettings, feature_matrix


def build_rf_model(settings: RFSettings) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(n_estimators=settings.n_estimators, max_depth=settings.max_depth, max_features=settings.max_features, min_samples_leaf=settings.min_samples_leaf, class_weight=settings.class_weight, criterion=settings.criterion, random_state=settings.random_state, n_jobs=settings.n_jobs)),
    ])


def train_rf(events: pd.DataFrame, settings: RFSettings) -> Pipeline:
    features = feature_matrix(events, settings.features, training=True)
    labels = events[settings.target]
    if labels.isna().any() or not labels.isin(LABELS).all():
        raise ValueError("Training labels must be complete and restricted to -2, 0, 2")
    model = build_rf_model(settings)
    model.fit(features, labels.astype(int))
    return model


def predict_rf(model: Pipeline, events: pd.DataFrame, features: tuple[str, ...]) -> pd.DataFrame:
    matrix = feature_matrix(events, features)
    if list(model.feature_names_in_) != list(features):
        raise ValueError("Saved model feature order differs from metadata")
    result = pd.DataFrame(index=events.index)
    if events.empty:
        result["RF_prediction"] = pd.Series(dtype="int64")
        for label in LABELS:
            result[f"RF_probability_{label}"] = pd.Series(dtype=float)
        return result
    # Parallel tree accumulation can vary in its last floating-point bits.
    # Use an inference-only shallow copy with a fixed summation order. The
    # trained forest, learned values and configured training n_jobs stay intact.
    inference = copy(model)
    forest = copy(model.named_steps["model"])
    forest.n_jobs = 1
    inference.steps = [("imputer", model.named_steps["imputer"]), ("model", forest)]
    result["RF_prediction"] = inference.predict(matrix).astype(int)
    probabilities = inference.predict_proba(matrix)
    for label in LABELS:
        locations = np.flatnonzero(model.classes_ == label)
        result[f"RF_probability_{label}"] = probabilities[:, locations[0]] if len(locations) else 0.
    if not result["RF_prediction"].isin(LABELS).all():
        raise ValueError("Unexpected RF prediction class")
    return result

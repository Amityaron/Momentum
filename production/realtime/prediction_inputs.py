"""Available event inputs for immediate inference with the model's fitted imputer."""
import pandas as pd
from production.rf_dataset import feature_matrix

IMMEDIATE_POLICY = "immediate_median_imputation_v1"


def prediction_inputs(events, features):
    frame = pd.DataFrame(events)
    for name in features:
        if name not in frame:
            frame[name] = None
    missing = feature_matrix(frame, features).isna().any(axis=1)
    return frame, int(missing.sum())

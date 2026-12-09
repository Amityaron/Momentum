"""Extend signed extreme labels while preserving the final 15 elapsed minutes."""
import pandas as pd

LABEL_POLICY = "extend_extremes_preserve_15m_v1"


def extend_extreme_labels(labels: pd.Series) -> pd.Series:
    """Use original contiguous runs, same-day adjacency and an inclusive cutoff."""
    if not isinstance(labels.index, pd.DatetimeIndex):
        raise ValueError("Labels require a DatetimeIndex")
    if labels.index.hasnans or not labels.index.is_unique or not labels.index.is_monotonic_increasing:
        raise ValueError("Label timestamps must be unique and chronological")
    result = labels.copy()
    values = labels.to_numpy()
    index = labels.index
    start = 0
    while start < len(labels):
        end = start + 1
        while end < len(labels) and index[end].date() == index[start].date() and values[end] == values[start]:
            end += 1
        value = values[start]
        if value in (-1, 1) and start > 0 and index[start - 1].date() == index[start].date() and values[start - 1] == 2 * value:
            cutoff = index[end - 1] - pd.Timedelta(minutes=15)
            if cutoff >= index[start]:
                positions = index[start:end] <= cutoff
                result.iloc[start:end] = result.iloc[start:end].where(~positions, 2 * value)
        start = end
    return result

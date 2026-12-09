"""Fixed-order confusion matrices and supplied RF diagnostic scores."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from production.rf_dataset import LABELS


def evaluate_rf(actual, predicted) -> dict:
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if not len(actual) or len(actual) != len(predicted) or not np.isin(actual, LABELS).all() or not np.isin(predicted, LABELS).all():
        raise ValueError("Evaluation requires nonempty aligned true/predicted labels in -2, 0, 2")
    actual, predicted = actual.astype(int), predicted.astype(int)
    counts = pd.DataFrame(confusion_matrix(actual, predicted, labels=LABELS), index=[f"true_{label}" for label in LABELS], columns=[f"pred_{label}" for label in LABELS])
    normalized = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)
    report = classification_report(actual, predicted, labels=LABELS, zero_division=0, output_dict=True)
    scores = {label: report[str(label)] for label in LABELS}
    base = (scores[-2]["f1-score"] + .5 * scores[0]["f1-score"] + scores[2]["f1-score"])
    def ratio(numerator, denominator):
        return float(numerator / denominator) if denominator else 0.
    g1 = ratio(counts.iloc[0, 0], counts.iloc[0, 0] + counts.iloc[2, 0])
    g2 = ratio(counts.iloc[2, 2], counts.iloc[2, 2] + counts.iloc[0, 2])
    metrics = {"accuracy": float(accuracy_score(actual, predicted)), "custom_score_base": base / 2.5, "custom_score": (base + 2 * g1 + 2 * g2) / 6.5, "g1_extreme_down_direction_score": g1, "g2_extreme_up_direction_score": g2, "macro_f1": float(np.mean([scores[label]["f1-score"] for label in LABELS])), "weighted_f1": sum(scores[label]["f1-score"] * scores[label]["support"] for label in LABELS) / len(actual)}
    for label in LABELS:
        for metric in ("precision", "recall"):
            metrics[f"{metric}_{label}"] = scores[label][metric]
        metrics[f"fbeta_{label}"] = scores[label]["f1-score"]
    return {"counts": counts, "normalized": normalized, "report": pd.DataFrame(report).T, "metrics": metrics}


def confusion_html(evaluation: dict) -> str:
    counts, normalized = evaluation["counts"], evaluation["normalized"]
    rows = []
    for i, name in enumerate(counts.index):
        cells = []
        for j in range(3):
            value = normalized.iloc[i, j]
            percent = "undefined" if pd.isna(value) else f"{value:.1%}"
            cells.append(f"<td>{counts.iloc[i, j]}<br>{percent}</td>")
        rows.append(f"<tr><th>{name}</th>{''.join(cells)}</tr>")
    header = "".join(f"<th>{name}</th>" for name in counts.columns)
    return f'<!doctype html><html lang="en"><meta charset="utf-8"><title>RF confusion matrix</title><body><h1>RF confusion matrix</h1><p>IN_SAMPLE training diagnostic. Rows are actual classes, columns are predictions. Percentages are normalized by actual class.</p><table border="1" cellpadding="14"><tr><th>Actual / predicted</th>{header}</tr>{"".join(rows)}</table></body></html>'

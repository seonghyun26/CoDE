"""Regression metrics shared by live evaluation and archived predictions."""

import numpy as np
from scipy.stats import pearsonr, spearmanr

from .validation import valid_metrics


def regression(predictions, labels) -> dict:
    x, y = np.asarray(predictions), np.asarray(labels)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 3:
        raise ValueError("Expected at least three aligned predictions and labels")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Non-finite prediction or label")
    if np.all(x == x[0]) or np.all(y == y[0]):
        raise ValueError("Undefined correlation for constant predictions or labels")
    metrics = {
        "n": len(x),
        "pearson": float(pearsonr(x, y)[0]),
        "spearman": float(spearmanr(x, y)[0]),
        "rmse": float(np.sqrt(((x - y) ** 2).mean())),
    }
    if not valid_metrics(metrics):
        raise ValueError("Invalid regression metrics")
    return metrics

"""Validate affinity metrics before reusing cached evaluations."""
import math


def valid_metrics(row, *, sign_free=False):
    try:
        for key in ("pearson", "spearman"):
            if not -1 <= float(row[key]) <= 1:
                return False
        if sign_free and row.get("rmse") in (None, ""):
            return True
        rmse = float(row["rmse"])
        return math.isfinite(rmse) and rmse >= 0
    except (ValueError, TypeError, KeyError):
        return False

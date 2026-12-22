from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_tpr_at_fpr(y: np.ndarray, s: np.ndarray, f: float) -> float:
    fp, tp, _ = roc_curve(y, s)
    return float(tp[fp <= f].max())


def compute_utility_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    h = (p >= 0.5).astype(int)
    return {
        "auprc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "fraud_recall_at_1pct_fpr": compute_tpr_at_fpr(y, p, 0.01),
        "precision_at_0.5": float(precision_score(y, h, zero_division=0)),
        "recall_at_0.5": float(recall_score(y, h, zero_division=0)),
    }


def aggregate_over_seeds(rs: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    if not rs:
        raise ValueError("aggregate_over_seeds needs at least one result")
    ks = [k for k, v in rs[0].items() if isinstance(v, int | float) and not isinstance(v, bool)]
    o: dict[str, dict[str, float]] = {}
    for k in ks:
        a = np.array([r[k] for r in rs], dtype=np.float64)
        o[k] = {
            "mean": float(a.mean()),
            "std": float(a.std(ddof=1)) if len(a) > 1 else float("nan"),
            "n": len(a),
        }
    return o

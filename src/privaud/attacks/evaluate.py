import logging
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from privaud.logs import get_structured_logger, log_structured_event

lg = get_structured_logger("privaud.attacks.evaluate")

SUBSETS = {"overall": None, "fraud": 1, "normal": 0}
FPR_LEVELS = {"0.1pct": 0.001, "1pct": 0.01}


def compute_tpr_at_fixed_fpr(fp: np.ndarray, tp: np.ndarray, f: float) -> float:
    return float(tp[fp <= f].max())


def evaluate_attack_subset(s: np.ndarray, m: np.ndarray, n: str, me: float) -> dict[str, Any]:
    nm, nn = int(m.sum()), int((~m).sum())
    o: dict[str, Any] = {f"{n}_n_members": nm, f"{n}_n_nonmembers": nn}
    if nm == 0 or nn == 0:
        log_structured_event(
            lg, "attack_subset_empty", logging.WARNING, subset=n, members=nm, nonmembers=nn
        )
        o[f"{n}_auc"] = float("nan")
        o[f"{n}_advantage"] = float("nan")
        for k in FPR_LEVELS:
            o[f"{n}_tpr_at_{k}_fpr"] = float("nan")
        return o
    fp, tp, _ = roc_curve(m, s)
    o[f"{n}_auc"] = float(roc_auc_score(m, s))
    o[f"{n}_advantage"] = float((tp - fp).max())
    for k, f in FPR_LEVELS.items():
        ef = nn * f
        if ef < me:
            log_structured_event(
                lg,
                "tpr_at_fpr_unstable_reported_nan",
                logging.WARNING,
                subset=n,
                fpr=f,
                nonmembers=nn,
                expected_false_positives=round(ef, 3),
                required=me,
            )
            o[f"{n}_tpr_at_{k}_fpr"] = float("nan")
        else:
            o[f"{n}_tpr_at_{k}_fpr"] = compute_tpr_at_fixed_fpr(fp, tp, f)
    return o


def evaluate_attack(
    scores: np.ndarray,
    is_member: np.ndarray,
    y: np.ndarray,
    me: float = 1.0,
) -> dict[str, Any]:
    s = np.asarray(scores, dtype=np.float64)
    m = np.asarray(is_member, dtype=bool)
    c = np.asarray(y).astype(np.int64)
    if not (len(s) == len(m) == len(c)):
        raise ValueError("scores, is_member and y must have the same length")
    if not np.isfinite(s).all():
        raise ValueError("attack scores contain NaN or infinite values")
    o: dict[str, Any] = {}
    for n, k in SUBSETS.items():
        w = np.ones(len(s), dtype=bool) if k is None else c == k
        o.update(evaluate_attack_subset(s[w], m[w], n, me))
    return o

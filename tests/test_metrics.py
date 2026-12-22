import math

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from privaud.metrics import aggregate_over_seeds, compute_tpr_at_fpr, compute_utility_metrics


def test_utility_metrics_match_sklearn_on_known_example() -> None:
    y = np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0])
    p = np.array([0.1, 0.2, 0.3, 0.6, 0.9, 0.7, 0.05, 0.4, 0.15, 0.25])
    m = compute_utility_metrics(y, p)
    assert m["auprc"] == pytest.approx(average_precision_score(y, p))
    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, p))
    assert m["precision_at_0.5"] == pytest.approx(2 / 3)
    assert m["recall_at_0.5"] == pytest.approx(2 / 3)
    assert m["fraud_recall_at_1pct_fpr"] == pytest.approx(2 / 3)


def test_tpr_at_fpr_on_separable_and_reversed_scores() -> None:
    y = np.array([0] * 200 + [1] * 10)
    s = np.concatenate([np.linspace(0, 0.5, 200), np.linspace(0.6, 1.0, 10)])
    assert compute_tpr_at_fpr(y, s, 0.01) == 1.0
    assert compute_tpr_at_fpr(y, -s, 0.01) == 0.0


def test_aggregate_over_seeds_mean_and_sample_std() -> None:
    rs = [
        {"auprc": 0.5, "roc_auc": 0.9},
        {"auprc": 0.7, "roc_auc": 0.9},
        {"auprc": 0.9, "roc_auc": 0.9},
    ]
    a = aggregate_over_seeds(rs)
    assert a["auprc"]["mean"] == pytest.approx(0.7)
    assert a["auprc"]["std"] == pytest.approx(0.2)
    assert a["roc_auc"]["std"] == pytest.approx(0.0)
    assert a["auprc"]["n"] == 3


def test_aggregate_single_seed_std_is_nan_and_empty_rejected() -> None:
    assert math.isnan(aggregate_over_seeds([{"auprc": 0.4}])["auprc"]["std"])
    with pytest.raises(ValueError):
        aggregate_over_seeds([])

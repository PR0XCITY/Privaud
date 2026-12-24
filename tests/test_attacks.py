import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import privaud.attacks.shadow as shadow_module
from privaud.attacks.evaluate import evaluate_attack
from privaud.attacks.loss_threshold import run_loss_threshold_attack
from privaud.attacks.scores import (
    compute_per_sample_loss,
    compute_scaled_logit_score,
    compute_true_label_confidence,
)
from privaud.attacks.shadow import fit_shadow_attack, run_shadow_attack
from privaud.data import build_membership_splits, make_torch_dataloaders
from privaud.models import FraudMLP
from privaud.train import train_nonprivate_mlp

OVERFIT_CFG = {"name": "overfit", "hidden": [256, 256], "dropout": 0.0, "lr": 0.003, "epochs": 300}
SHADOW_CFG = {"num_shadows": 2, "batch_size": 32, "max_attack_rows_per_class": 1000}


@pytest.fixture
def random_label_frame(synthetic_frame: pd.DataFrame) -> pd.DataFrame:
    r = np.random.default_rng(11)
    return synthetic_frame.assign(Class=r.permutation(synthetic_frame["Class"].to_numpy()))


def build_overfitted_target(df: pd.DataFrame) -> tuple:
    sp = build_membership_splits(df, 0, od=None)
    tl, el, _ = make_torch_dataloaders(df, sp, bs=16, seed=0)
    m = train_nonprivate_mlp(OVERFIT_CFG, (tl, el), 0).model
    return sp, m, el["members"].dataset.tensors, el["nonmembers"].dataset.tensors


def test_score_functions_shapes_and_values() -> None:
    torch.manual_seed(0)
    m = FraudMLP()
    x, y = torch.randn(9, 30), torch.tensor([0, 1, 0, 1, 1, 0, 0, 0, 1], dtype=torch.float32)
    c = compute_true_label_confidence(m, x, y)
    ls = compute_per_sample_loss(m, x, y)
    assert c.shape == ls.shape == (9,)
    np.testing.assert_allclose(ls, -np.log(c), rtol=1e-4, atol=1e-6)
    s = compute_scaled_logit_score(np.array([0.0, 0.5, 1.0]))
    assert np.isfinite(s).all()
    assert s[1] == pytest.approx(0.0)
    assert s[0] < 0 < s[2]


def test_overfitted_model_leaks_to_loss_attack(random_label_frame: pd.DataFrame) -> None:
    _, m, mb, nm = build_overfitted_target(random_label_frame)
    o = run_loss_threshold_attack(m, mb, nm)
    r = evaluate_attack(o.scores, o.is_member, o.y)
    assert r["overall_auc"] > 0.65
    assert r["overall_advantage"] > 0.3


def test_random_scores_give_chance_auc() -> None:
    r = np.random.default_rng(0)
    n = 40000
    m = r.random(n) < 0.5
    y = (r.random(n) < 0.1).astype(int)
    e = evaluate_attack(r.random(n), m, y)
    assert abs(e["overall_auc"] - 0.5) < 0.02
    assert abs(e["fraud_auc"] - 0.5) < 0.05
    assert e["overall_advantage"] < 0.05


def test_per_class_metrics_use_only_rows_of_that_class() -> None:
    r = np.random.default_rng(1)
    y = np.array([1] * 400 + [0] * 4000)
    m = r.random(len(y)) < 0.5
    s = np.where(y == 1, m.astype(float), 1.0 - m.astype(float)) + r.random(len(y)) * 0.01
    e = evaluate_attack(s, m, y)
    assert e["fraud_auc"] == pytest.approx(1.0)
    assert e["normal_auc"] == pytest.approx(0.0, abs=1e-3)
    assert e["fraud_n_members"] + e["fraud_n_nonmembers"] == 400
    assert e["normal_n_members"] + e["normal_n_nonmembers"] == 4000
    s2 = s.copy()
    s2[y == 0] = r.random(4000)
    e2 = evaluate_attack(s2, m, y)
    for k in ("fraud_auc", "fraud_tpr_at_1pct_fpr", "fraud_advantage"):
        assert e2[k] == e[k]


def test_small_subset_tpr_reported_as_nan() -> None:
    r = np.random.default_rng(2)
    y = np.array([1] * 300 + [0] * 20000)
    m = r.random(len(y)) < 0.5
    e = evaluate_attack(r.random(len(y)), m, y)
    assert math.isnan(e["fraud_tpr_at_0.1pct_fpr"])
    assert not math.isnan(e["fraud_tpr_at_1pct_fpr"])
    assert not math.isnan(e["normal_tpr_at_0.1pct_fpr"])
    assert not math.isnan(e["overall_tpr_at_0.1pct_fpr"])


def test_evaluate_attack_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        evaluate_attack(np.array([0.1, 0.2]), np.array([True]), np.array([0, 1]))
    with pytest.raises(ValueError):
        evaluate_attack(np.array([0.1, np.nan]), np.array([True, False]), np.array([0, 1]))


def test_shadow_attack_runs_and_caching_reloads(
    tmp_path: Path, random_label_frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    sp, m, mb, nm = build_overfitted_target(random_label_frame)
    tc = {**OVERFIT_CFG, "epochs": 40}
    a = fit_shadow_attack(tc, SHADOW_CFG, random_label_frame, sp, 0, tmp_path)
    assert a.trained_shadows == 2
    assert a.loaded_shadows == 0
    assert set(a.classifiers) == {0, 1}
    assert len(list(a.cache_dir.glob("shadow_*.safetensors"))) == 2
    o = run_shadow_attack(m, mb, nm, a)
    assert len(o.scores) == len(mb[1]) + len(nm[1])
    assert ((o.scores >= 0) & (o.scores <= 1)).all()

    def fail_if_retrained(*_: object, **__: object) -> None:
        raise AssertionError("shadow model was retrained instead of loaded from cache")

    monkeypatch.setattr(shadow_module, "train_nonprivate_model", fail_if_retrained)
    b = fit_shadow_attack(tc, SHADOW_CFG, random_label_frame, sp, 0, tmp_path)
    assert b.trained_shadows == 0
    assert b.loaded_shadows == 2
    assert b.cache_dir == a.cache_dir
    np.testing.assert_allclose(run_shadow_attack(m, mb, nm, b).scores, o.scores)


def test_shadow_cache_key_changes_with_config(
    tmp_path: Path, random_label_frame: pd.DataFrame
) -> None:
    sp = build_membership_splits(random_label_frame, 0, od=None)
    tc = {**OVERFIT_CFG, "epochs": 3}
    a = fit_shadow_attack(tc, SHADOW_CFG, random_label_frame, sp, 0, tmp_path)
    b = fit_shadow_attack({**tc, "lr": 0.005}, SHADOW_CFG, random_label_frame, sp, 0, tmp_path)
    c = fit_shadow_attack(tc, SHADOW_CFG, random_label_frame, sp, 1, tmp_path)
    assert len({a.cache_dir, b.cache_dir, c.cache_dir}) == 3


def test_loss_attack_scores_stay_distinct_when_loss_underflows() -> None:
    torch.manual_seed(3)
    m = FraudMLP(hs=(8,))
    with torch.no_grad():
        m.net[-1].weight.mul_(1e4)
    x = torch.randn(400, 30)
    y = torch.zeros(400)
    ls = compute_per_sample_loss(m, x[:200], y[:200])
    o = run_loss_threshold_attack(m, (x[:200], y[:200]), (x[200:], y[200:]))
    assert len(np.unique(ls)) < 200
    assert len(np.unique(o.scores)) == 400
    w = ls > 1e-6
    assert (np.argsort(-ls[w], kind="stable") == np.argsort(o.scores[:200][w], kind="stable")).all()

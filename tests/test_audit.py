import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom
from tests.conftest import make_synthetic_creditcard_frame

from privaud.attacks.loss_threshold import run_loss_threshold_attack
from privaud.audit import (
    PrivacyViolationError,
    audit_canary_scores,
    build_canary_split,
    check_bounds_respect_promise,
    compute_epsilon_lower_bound,
    count_correct_guesses,
    summarise_audit_retest,
    summarise_privacy_audit,
)
from privaud.data import build_membership_splits, build_tensor_dataset, make_torch_dataloaders
from privaud.train import train_nonprivate_mlp

KS = [0, 10, 20, 40]


def build_noisy_label_frame() -> pd.DataFrame:
    df = make_synthetic_creditcard_frame(n=800, nf=200)
    r = np.random.default_rng(3)
    df["Class"] = r.permutation(df["Class"].to_numpy())
    return df


def test_overfit_model_gives_a_positive_bound() -> None:
    df = build_noisy_label_frame()
    sp = build_membership_splits(df, 0, od=None)
    cs = build_canary_split(sp, df["Class"].to_numpy(), 200, 0.5, 1)
    tl, el, sc = make_torch_dataloaders(df, cs.splits, bs=32, seed=0)
    c = {"name": "overfit", "hidden": [256], "dropout": 0.0, "lr": 0.005, "epochs": 80}
    m = train_nonprivate_mlp(c, (tl, el), 0).model
    a = build_tensor_dataset(df.iloc[cs.canaries[cs.included]], sc).tensors
    b = build_tensor_dataset(df.iloc[cs.canaries[~cs.included]], sc).tensors
    o = run_loss_threshold_attack(m, a, b)
    r = audit_canary_scores(o.scores, o.is_member, KS, KS, 0.05, 0)
    assert r["epsilon_lower_bound"] > 0.5


def test_chance_level_guesses_give_zero() -> None:
    assert compute_epsilon_lower_bound(50, 100) == 0.0
    assert compute_epsilon_lower_bound(0, 0) == 0.0
    b = np.tile([True, False], 100)
    s = np.repeat(np.arange(100.0), 2)
    o = audit_canary_scores(s, b, [0, 100], [0, 100], 0.05, 0)
    assert o["epsilon_lower_bound"] == 0.0


def test_bound_inverts_the_binomial_tail() -> None:
    e = compute_epsilon_lower_bound(90, 100)
    q = math.exp(e) / (1 + math.exp(e))
    assert binom.sf(89, 100, q) == pytest.approx(0.05, abs=1e-4)
    assert compute_epsilon_lower_bound(95, 100) > e
    with pytest.raises(ValueError):
        compute_epsilon_lower_bound(5, 4)


def test_guess_counting_uses_top_and_bottom() -> None:
    s = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    b = np.array([True, False, True, True, False])
    assert count_correct_guesses(s, b, 2, 1) == 2
    assert count_correct_guesses(s, b, 0, 2) == 1


def test_canaries_are_the_only_uncertain_rows() -> None:
    df = build_noisy_label_frame()
    y = df["Class"].to_numpy()
    sp = build_membership_splits(df, 0, od=None)
    cs = build_canary_split(sp, y, 150, 0.5, 2)
    tr = cs.splits["members"]
    np.testing.assert_array_equal(np.intersect1d(tr, cs.canaries), cs.canaries[cs.included])
    pool = np.concatenate([sp["members"], sp["nonmembers"]])
    assert y[cs.canaries].sum() == min(150, y[pool].sum())
    assert np.intersect1d(tr, sp["reference"]).size == 0


def test_exceeding_the_promise_is_an_error() -> None:
    d = pd.DataFrame(
        {
            "epsilon": [math.inf, 1.0],
            "seed": [0, 0],
            "group": ["all", "all"],
            "epsilon_lower_bound": [3.0, 1.1],
            "epsilon_lower_bound_corrected": [2.0, 0.1],
            "attack_auc": [0.6, 0.5],
            "canaries": [1000, 1000],
            "epsilon_spent": [math.inf, 0.99],
            "settings_tried": [48, 48],
        }
    )
    check_bounds_respect_promise(d)
    assert summarise_privacy_audit(d)["epsilon"].tolist() == [math.inf, 1.0]
    d.loc[1, "epsilon_lower_bound_corrected"] = 1.2
    with pytest.raises(PrivacyViolationError):
        check_bounds_respect_promise(d)


def test_retest_pools_guesses_and_corrects_for_settings() -> None:
    d = pd.DataFrame(
        {
            "epsilon": [1.0] * 4,
            "group": ["all"] * 4,
            "k_plus": [0, 0, 5, 5],
            "k_minus": [10, 10, 5, 5],
            "correct": [9, 9, 5, 5],
            "guesses": [10] * 4,
        }
    )
    o = summarise_audit_retest(d, 0.05)
    assert o["guesses"].tolist() == [20, 20]
    assert o["pooled_lower_bound"][0] == pytest.approx(compute_epsilon_lower_bound(18, 20))
    assert o["pooled_lower_bound_corrected"][0] < o["pooled_lower_bound"][0]
    assert o["pooled_lower_bound"][1] == 0.0

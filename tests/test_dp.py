import math
from pathlib import Path

import pandas as pd
import pytest
import torch

import privaud.attacks.shadow as shadow_module
from privaud.attacks.shadow import fit_shadow_attack
from privaud.data import build_membership_splits, make_torch_dataloaders
from privaud.dp import compute_noise_multiplier_for_budget, train_private_mlp
from privaud.experiments import evaluate_private_setting, summarise_mean_and_std
from privaud.models import FraudMLP, load_fraud_mlp_safetensors

DP_CFG = {
    "name": "dp_t",
    "hidden": [16, 8],
    "lr": 0.01,
    "epochs": 3,
    "epsilon": 2.0,
    "delta": 1e-6,
    "max_grad_norm": 1.0,
    "accountant": "prv",
    "pos_weight": 5.0,
}
SHADOW_CFG = {"num_shadows": 2, "batch_size": 32, "max_attack_rows_per_class": 1000}


def train_on_synthetic_frame(df: pd.DataFrame, s: int = 0, **kw: object) -> object:
    sp = build_membership_splits(df, s, od=None)
    tl, el, _ = make_torch_dataloaders(df, sp, bs=32, seed=s)
    return train_private_mlp({**DP_CFG, **kw}, (tl, el), s)


def test_spent_epsilon_stays_within_target(synthetic_frame: pd.DataFrame) -> None:
    o = train_on_synthetic_frame(synthetic_frame)
    assert 0 < o.privacy["epsilon_spent"] <= 2.0
    assert o.privacy["epsilon_spent"] > 1.9
    assert o.privacy["noise_multiplier"] > 0


def test_smaller_epsilon_needs_more_noise() -> None:
    ns = [
        compute_noise_multiplier_for_budget(e, 1e-6, 1 / 63, 200, "prv")
        for e in (math.inf, 10.0, 2.0, 0.5)
    ]
    assert ns[0] == 0.0
    assert ns == sorted(ns)
    assert len(set(ns)) == 4


def test_infinite_epsilon_reports_no_guarantee(synthetic_frame: pd.DataFrame) -> None:
    o = train_on_synthetic_frame(synthetic_frame, epsilon=math.inf)
    assert o.privacy["noise_multiplier"] == 0.0
    assert math.isinf(o.privacy["epsilon_spent"])


def test_private_training_is_seeded(synthetic_frame: pd.DataFrame) -> None:
    a = train_on_synthetic_frame(synthetic_frame, 1).model.state_dict()
    b = train_on_synthetic_frame(synthetic_frame, 1).model.state_dict()
    c = train_on_synthetic_frame(synthetic_frame, 2).model.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not all(torch.equal(a[k], c[k]) for k in a)


def test_private_model_is_plain_module_and_reloads(
    tmp_path: Path, synthetic_frame: pd.DataFrame
) -> None:
    o = train_on_synthetic_frame(synthetic_frame, output_dir=str(tmp_path))
    assert type(o.model) is FraudMLP
    x = torch.randn(5, 30)
    assert torch.equal(load_fraud_mlp_safetensors(DP_CFG, o.path)(x), o.model(x))


@pytest.mark.parametrize(
    "kw",
    [{"epsilon": 0.0}, {"epsilon": math.nan}, {"delta": 1.0}, {"max_grad_norm": 0.0}],
)
def test_invalid_privacy_settings_are_rejected(synthetic_frame: pd.DataFrame, kw: dict) -> None:
    with pytest.raises(ValueError):
        train_on_synthetic_frame(synthetic_frame, **kw)


def test_shadows_of_private_targets_are_trained_privately(
    tmp_path: Path, synthetic_frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_if_nonprivate(*_: object, **__: object) -> None:
        raise AssertionError("shadow of a private target used nonprivate training")

    monkeypatch.setattr(shadow_module, "train_nonprivate_mlp", fail_if_nonprivate)
    sp = build_membership_splits(synthetic_frame, 0, od=None)
    a = fit_shadow_attack(DP_CFG, SHADOW_CFG, synthetic_frame, sp, 0, tmp_path)
    b = fit_shadow_attack({**DP_CFG, "epsilon": 1.0}, SHADOW_CFG, synthetic_frame, sp, 0, tmp_path)
    assert a.trained_shadows == b.trained_shadows == 2
    assert a.cache_dir != b.cache_dir


def test_dp_sweep_produces_one_row_per_setting(
    tmp_path: Path, synthetic_frame: pd.DataFrame
) -> None:
    cf = {
        "attacks": ["loss_threshold", "shadow"],
        "output_dir": "models",
        "shadow_cache_dir": "shadow",
        "min_expected_false_positives": 1.0,
        "model": {"hidden": [8], "lr": 0.01, "epochs": 1, "batch_size": 32},
        "privacy": {k: DP_CFG[k] for k in ("delta", "max_grad_norm", "accountant", "pos_weight")},
        "shadow": SHADOW_CFG,
    }
    sc = {
        "target_fraction": 0.5,
        "member_fraction": 0.5,
        "validation_fraction": 0.1,
        "output_dir": "splits",
    }
    at = []
    for e in (math.inf, 2.0):
        u, r = evaluate_private_setting(synthetic_frame, 0, e, cf, sc, tmp_path)
        assert u["epsilon"] == e
        at.extend(r)
    assert len(at) == 4
    sm = summarise_mean_and_std(pd.DataFrame(at), ["epsilon", "attack"])
    assert len(sm) == 4
    assert (sm["n_seeds"] == 1).all()

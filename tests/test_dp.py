import math
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch import nn

from privaud.data import build_membership_splits, make_torch_dataloaders
from privaud.dp import (
    check_spent_epsilon_close_to_target,
    make_module_dp_compatible,
    train_dp_mlp,
)
from privaud.experiments import (
    evaluate_dp_utility,
    evaluate_sweep_setting_on_validation,
    summarise_dp_sweep,
    summarise_dp_utility,
)
from privaud.models import FraudMLP, load_fraud_mlp_safetensors
from privaud.train import train_nonprivate_mlp

DP_CFG = {
    "name": "t",
    "hidden": [16, 8],
    "dropout": 0.0,
    "batch_size": 32,
    "lr": 0.01,
    "epochs": 1,
    "delta": 1e-6,
    "max_grad_norm": 1.0,
    "pos_weight": 5.0,
}
SPLIT_CFG = {"target_fraction": 0.5, "member_fraction": 0.5, "validation_fraction": 0.1}


def build_synthetic_loaders(df: pd.DataFrame, s: int = 0) -> tuple:
    sp = build_membership_splits(df, s, od=None)
    tl, el, _ = make_torch_dataloaders(df, sp, bs=32, seed=s)
    return tl, el


@pytest.mark.parametrize("e", [0.5, 2.0])
def test_one_epoch_spends_epsilon_close_to_target(synthetic_frame: pd.DataFrame, e: float) -> None:
    o = train_dp_mlp(DP_CFG, build_synthetic_loaders(synthetic_frame), 0, e)
    assert len(o.history) == 1
    assert math.isfinite(o.epsilon_spent)
    assert o.epsilon_spent == pytest.approx(e, rel=0.05)


def test_saved_dp_model_reloads_with_weights_only(
    tmp_path: Path, synthetic_frame: pd.DataFrame
) -> None:
    ld = build_synthetic_loaders(synthetic_frame)
    o = train_dp_mlp({**DP_CFG, "output_dir": str(tmp_path)}, ld, 0, 2.0)
    assert type(o.model) is FraudMLP
    assert not any(k.startswith("_module.") for k in o.model.state_dict())
    x = ld[1]["nonmembers"].dataset.tensors[0]
    assert torch.equal(load_fraud_mlp_safetensors(DP_CFG, o.path)(x), o.model(x))
    p = tmp_path / "state.pt"
    torch.save(o.model.state_dict(), p)
    m = FraudMLP(hs=(16, 8))
    m.load_state_dict(torch.load(p, weights_only=True))
    assert torch.equal(m(x), o.model(x))


def test_infinite_epsilon_matches_nonprivate_trainer(synthetic_frame: pd.DataFrame) -> None:
    c = {**DP_CFG, "epochs": 3}
    a = train_dp_mlp(c, build_synthetic_loaders(synthetic_frame), 0, math.inf)
    b = train_nonprivate_mlp(c, build_synthetic_loaders(synthetic_frame), 0)
    sa, sb = a.model.state_dict(), b.model.state_dict()
    assert math.isinf(a.epsilon_spent)
    assert all(torch.equal(sa[k], sb[k]) for k in sb)


def test_dp_training_is_seeded(synthetic_frame: pd.DataFrame) -> None:
    ws = [
        train_dp_mlp(DP_CFG, build_synthetic_loaders(synthetic_frame, s), s, 2.0).model.state_dict()
        for s in (1, 1, 2)
    ]
    assert all(torch.equal(ws[0][k], ws[1][k]) for k in ws[0])
    assert not all(torch.equal(ws[0][k], ws[2][k]) for k in ws[0])


def test_incompatible_layers_are_fixed() -> None:
    m = make_module_dp_compatible(nn.Sequential(nn.Linear(4, 32), nn.BatchNorm1d(32)))
    assert not any(isinstance(k, nn.modules.batchnorm._BatchNorm) for k in m.modules())


def test_epsilon_far_from_target_is_rejected() -> None:
    check_spent_epsilon_close_to_target(1.96, 2.0)
    for sp in (1.8, 2.2, math.inf):
        with pytest.raises(RuntimeError):
            check_spent_epsilon_close_to_target(sp, 2.0)


@pytest.mark.parametrize(
    ("e", "kw"),
    [(0.0, {}), (math.nan, {}), (1.0, {"delta": 1.0}), (1.0, {"max_grad_norm": 0.0})],
)
def test_invalid_privacy_settings_are_rejected(
    synthetic_frame: pd.DataFrame, e: float, kw: dict
) -> None:
    with pytest.raises(ValueError):
        train_dp_mlp({**DP_CFG, **kw}, build_synthetic_loaders(synthetic_frame), 0, e)


def test_utility_and_sweep_summaries(synthetic_frame: pd.DataFrame) -> None:
    rs = [
        evaluate_dp_utility(synthetic_frame, DP_CFG, SPLIT_CFG, s, e)
        for e in (math.inf, 2.0)
        for s in (0, 1)
    ]
    u = summarise_dp_utility(pd.DataFrame(rs))
    assert list(u["epsilon_target"]) == [math.inf, 2.0]
    assert (u["n_seeds"] == 2).all()
    assert u["auprc_std"].notna().all()
    r = evaluate_sweep_setting_on_validation(synthetic_frame, DP_CFG, SPLIT_CFG, 0, 2.0)
    assert set(r) == {"max_grad_norm", "lr", "seed", "val_auprc"}
    t = summarise_dp_sweep(
        pd.DataFrame([{**r, "val_auprc": 0.1}, {**r, "lr": 0.5, "val_auprc": 0.9}])
    )
    assert t.iloc[0]["lr"] == 0.5

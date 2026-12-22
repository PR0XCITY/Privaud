from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from privaud.data import build_membership_splits, make_torch_dataloaders
from privaud.models import FraudMLP, build_fraud_mlp_from_config, load_fraud_mlp_safetensors
from privaud.train import (
    compute_mean_unweighted_bce,
    predict_xgboost_probabilities,
    train_nonprivate_mlp,
    train_xgboost_reference,
)

MLP_CFG = {"name": "t", "hidden": [16, 8], "dropout": 0.0, "lr": 0.01, "epochs": 15}


def build_synthetic_loaders(df: pd.DataFrame, s: int = 0) -> tuple:
    sp = build_membership_splits(df, s, od=None)
    tl, el, _ = make_torch_dataloaders(df, sp, bs=32, seed=s)
    return sp, tl, el


def test_forward_returns_one_logit_per_row() -> None:
    m = FraudMLP()
    assert m(torch.randn(7, 30)).shape == (7,)


def test_model_has_no_batchnorm_and_optional_groupnorm() -> None:
    a = build_fraud_mlp_from_config({"hidden": [64, 32], "dropout": 0.2})
    b = build_fraud_mlp_from_config({"hidden": [64, 32], "group_norm_groups": 4})
    for m in (a, b):
        assert not any(isinstance(k, nn.modules.batchnorm._BatchNorm) for k in m.modules())
    assert sum(isinstance(k, nn.Dropout) for k in a.modules()) == 2
    assert sum(isinstance(k, nn.GroupNorm) for k in b.modules()) == 2


def test_training_reduces_member_loss(synthetic_frame: pd.DataFrame) -> None:
    _, tl, el = build_synthetic_loaders(synthetic_frame)
    torch.manual_seed(0)
    l0 = compute_mean_unweighted_bce(build_fraud_mlp_from_config(MLP_CFG), el["members"])
    o = train_nonprivate_mlp(MLP_CFG, (tl, el), 0)
    assert compute_mean_unweighted_bce(o.model, el["members"]) < l0 * 0.5
    assert len(o.history) == MLP_CFG["epochs"]


def test_same_seed_gives_same_weights(synthetic_frame: pd.DataFrame) -> None:
    ws = []
    for _ in range(2):
        _, tl, el = build_synthetic_loaders(synthetic_frame, 1)
        ws.append(train_nonprivate_mlp(MLP_CFG, (tl, el), 1).model.state_dict())
    for k in ws[0]:
        assert torch.equal(ws[0][k], ws[1][k])


def test_early_stopping_stops_and_restores_best(synthetic_frame: pd.DataFrame) -> None:
    _, tl, el = build_synthetic_loaders(synthetic_frame)
    c = {**MLP_CFG, "epochs": 200, "early_stopping": {"patience": 2}}
    o = train_nonprivate_mlp(c, (tl, el), 0)
    assert len(o.history) < 200
    assert o.best_epoch == max(o.history, key=_validation_auprc_of)["epoch"]


def _validation_auprc_of(h: dict) -> float:
    return h["val_auprc"]


def test_model_saved_with_safetensors_and_reloads(
    tmp_path: Path, synthetic_frame: pd.DataFrame
) -> None:
    _, tl, el = build_synthetic_loaders(synthetic_frame)
    o = train_nonprivate_mlp({**MLP_CFG, "epochs": 2, "output_dir": str(tmp_path)}, (tl, el), 0)
    assert o.path == tmp_path / "t" / "seed_0.safetensors"
    m = load_fraud_mlp_safetensors(MLP_CFG, o.path)
    x = el["nonmembers"].dataset.tensors[0]
    assert torch.equal(m(x), o.model(x))


def test_xgboost_reference_is_seeded(tmp_path: Path, synthetic_frame: pd.DataFrame) -> None:
    sp = build_membership_splits(synthetic_frame, 0, od=None)
    c = {"name": "x", "params": {"n_estimators": 20, "max_depth": 2, "subsample": 0.8}}
    a = train_xgboost_reference(c, synthetic_frame, sp, 0)
    b = train_xgboost_reference({**c, "output_dir": str(tmp_path)}, synthetic_frame, sp, 0)
    nm = synthetic_frame.iloc[sp["nonmembers"]]
    pa = predict_xgboost_probabilities(a.model, nm)
    np.testing.assert_allclose(pa, predict_xgboost_probabilities(b.model, nm))
    assert ((pa >= 0) & (pa <= 1)).all()
    assert b.path is not None
    assert b.path.is_file()

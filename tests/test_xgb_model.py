from pathlib import Path

import numpy as np
import pandas as pd
import torch

from privaud.data import build_membership_splits, make_torch_dataloaders
from privaud.xgb_model import (
    evaluate_tuning_settings,
    fit_xgboost_on_loader,
    load_target_model,
    summarise_tuning,
    train_nonprivate_model,
)

CFG = {
    "name": "xgb_tiny",
    "kind": "xgboost",
    "params": {"n_estimators": 15, "max_depth": 3, "learning_rate": 0.2, "n_jobs": 1},
}


def test_logit_matches_predict_proba_and_survives_reload(
    tmp_path: Path, synthetic_frame: pd.DataFrame
) -> None:
    sp = build_membership_splits(synthetic_frame, 0, od=None)
    tl, el, _ = make_torch_dataloaders(synthetic_frame, sp, bs=32)
    o = train_nonprivate_model({**CFG, "output_dir": str(tmp_path)}, (tl, el), 0)
    x = el["nonmembers"].dataset.tensors[0]
    c, _ = fit_xgboost_on_loader(CFG["params"], tl, 0)
    p = torch.sigmoid(o.model(x)).numpy()
    np.testing.assert_allclose(p, c.predict_proba(x.numpy())[:, 1], atol=1e-6)
    m = load_target_model(CFG, o.path)
    np.testing.assert_array_equal(m(x).numpy(), o.model(x).numpy())


def test_tuning_covers_the_grid(synthetic_frame: pd.DataFrame) -> None:
    sp = build_membership_splits(synthetic_frame, 0, od=None)
    ld = make_torch_dataloaders(synthetic_frame, sp, bs=32)[:2]
    tg = {
        "max_depth": [2, 3],
        "learning_rate": [0.1],
        "n_estimators": [5, 10],
        "params": {"n_jobs": 1},
    }
    d = summarise_tuning(pd.DataFrame(evaluate_tuning_settings(tg, ld, 0)))
    assert len(d) == 4
    assert d["val_auprc_mean"].is_monotonic_decreasing

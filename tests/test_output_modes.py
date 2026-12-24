import numpy as np
import pandas as pd
import torch
from torch import nn

from privaud.attacks.rmia import RmiaSignals
from privaud.attacks.shadow import train_or_load_reference_models
from privaud.data import build_membership_splits
from privaud.output_modes import (
    compute_label_only_scores,
    convert_rounded_probability_to_logit,
    round_rmia_signals,
    summarise_output_modes,
    tune_label_only_sigma,
)


class FirstFeatureModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, 0]


def test_label_only_score_is_higher_far_from_the_boundary() -> None:
    x = np.array([[5.0, 0.0], [0.1, 0.0], [-5.0, 0.0], [5.0, 0.0]], dtype=np.float32)
    y = np.array([1, 1, 0, 0])
    s = compute_label_only_scores(FirstFeatureModel(), x, y, 1.0, 400, 0, br=500)
    assert s[0] == 1.0
    assert 0.4 < s[1] < 0.7
    assert s[2] == 1.0
    assert s[3] == 0.0
    t = compute_label_only_scores(FirstFeatureModel(), x, y, 1.0, 400, 0, br=500)
    np.testing.assert_array_equal(s, t)


def test_rounding_keeps_two_decimals_and_finite_logits() -> None:
    p = np.array([0.0, 0.004, 0.126, 0.999])
    g = round_rmia_signals(RmiaSignals(p, p, p[None], p[None]), 2)
    np.testing.assert_allclose(g.target_x, [0.0, 0.0, 0.13, 1.0])
    z = convert_rounded_probability_to_logit(g.target_x, 2)
    assert np.isfinite(z).all()
    assert z[0] == z[1] < z[2] < z[3]


def test_sigma_is_tuned_on_reference_models_only(tmp_path, synthetic_frame: pd.DataFrame) -> None:
    sp = build_membership_splits(synthetic_frame, 0, od=None)
    tc = {"name": "t", "hidden": [16], "dropout": 0.0, "lr": 0.01, "epochs": 5}
    rc = {"num_shadows": 2, "batch_size": 32, "population_size": 20}
    rs = train_or_load_reference_models(tc, rc, synthetic_frame, sp, 0, tmp_path)
    lc = {
        "sigmas": [0.1, 1.0],
        "tuning_models": 2,
        "tuning_perturbations": 5,
        "tuning_rows_per_class": 10,
        "batch_rows": 1000,
    }
    b, au = tune_label_only_sigma(rs, synthetic_frame, lc, 0, 0.5)
    assert set(au) == {"0.1", "1"}
    assert au[f"{b:g}"] == max(au.values())


def test_summary_has_one_row_per_mode() -> None:
    k = [f"{b}_{m}" for b in ("overall", "fraud", "normal") for m in ("auc", "tpr_at_0.1pct_fpr")]
    k += [f"{b}_tpr_at_1pct_fpr" for b in ("overall", "fraud", "normal")]
    d = pd.DataFrame(
        [
            {
                "seed": s,
                "target": "a",
                "output": o,
                "attack": "rmia",
                "sigma": np.nan,
                "decisions_changed_if_client_thresholds_rounded": 0.0,
                **dict.fromkeys(k, 0.5 + 0.1 * s),
            }
            for s in (0, 1)
            for o in ("full", "rounded")
        ]
    )
    o = summarise_output_modes(d)
    assert len(o) == 2
    assert o["fraud_auc_mean"].tolist() == [0.55, 0.55]

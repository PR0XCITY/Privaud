import numpy as np
import pandas as pd
import torch
from torch import nn

from privaud.attacks.scores import (
    AttackOutput,
    compute_true_label_logit,
    stack_member_nonmember_labels,
)
from privaud.attacks.shadow import ReferenceModelSet, compute_reference_true_label_logits

VARIANCE_MODES = ("global", "per_example")
MIN_STD = 1e-6


def estimate_out_distribution(zr: np.ndarray, vm: str) -> tuple[np.ndarray, np.ndarray]:
    if vm not in VARIANCE_MODES:
        raise ValueError(f"variance must be one of {VARIANCE_MODES}, got {vm}")
    if len(zr) < 2:
        raise ValueError("LiRA needs at least two reference models to estimate a variance")
    v = zr.var(axis=0, ddof=1)
    if vm == "global":
        v = np.full_like(v, v.mean())
    return zr.mean(axis=0), np.maximum(np.sqrt(v), MIN_STD)


def compute_offline_lira_scores(zt: np.ndarray, zr: np.ndarray, vm: str = "global") -> np.ndarray:
    mu, sd = estimate_out_distribution(zr, vm)
    return -torch.special.log_ndtr(torch.from_numpy((mu - zt) / sd)).numpy()


def run_lira_attack(
    target_model: nn.Module,
    members: tuple[torch.Tensor, torch.Tensor],
    nonmembers: tuple[torch.Tensor, torch.Tensor],
    df: pd.DataFrame,
    splits: dict[str, np.ndarray],
    references: ReferenceModelSet,
    variance: str = "global",
) -> AttackOutput:
    im, y = stack_member_nonmember_labels(members, nonmembers)
    zt = np.concatenate(
        [
            compute_true_label_logit(target_model, *members),
            compute_true_label_logit(target_model, *nonmembers),
        ]
    )
    ix = np.concatenate([splits["members"], splits["nonmembers"]])
    zr = compute_reference_true_label_logits(references, df, ix)
    return AttackOutput(scores=compute_offline_lira_scores(zt, zr, variance), is_member=im, y=y)

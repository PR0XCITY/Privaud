from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from privaud.attacks.scores import (
    AttackOutput,
    compute_true_label_logit,
    convert_logit_to_probability,
    stack_member_nonmember_labels,
)
from privaud.attacks.shadow import ReferenceModelSet, compute_reference_true_label_logits
from privaud.data import build_feature_scaler


@dataclass(frozen=True)
class RmiaSignals:
    target_x: np.ndarray
    target_z: np.ndarray
    reference_x: np.ndarray
    reference_z: np.ndarray


def estimate_offline_marginal_probability(pr: np.ndarray, a: float) -> np.ndarray:
    if not 0 <= a <= 1:
        raise ValueError(f"offline_a must be in [0, 1], got {a}")
    return 0.5 * ((1.0 + a) * pr.mean(axis=0) + (1.0 - a))


def compute_offline_rmia_scores(sg: RmiaSignals, a: float, g: float) -> np.ndarray:
    if g <= 0:
        raise ValueError(f"gamma must be positive, got {g}")
    if len(sg.target_z) == 0:
        raise ValueError("RMIA needs a non-empty population set")
    f = np.finfo(np.float64).tiny
    rx = sg.target_x / np.maximum(estimate_offline_marginal_probability(sg.reference_x, a), f)
    rz = sg.target_z / np.maximum(estimate_offline_marginal_probability(sg.reference_z, a), f)
    return np.searchsorted(np.sort(rz), rx / g, side="left") / len(rz)


def collect_rmia_signals(
    target_model: nn.Module,
    members: tuple[torch.Tensor, torch.Tensor],
    nonmembers: tuple[torch.Tensor, torch.Tensor],
    df: pd.DataFrame,
    splits: dict[str, np.ndarray],
    references: ReferenceModelSet,
    scaler_rows: np.ndarray | None = None,
) -> RmiaSignals:
    zx = np.concatenate(
        [
            compute_true_label_logit(target_model, *members),
            compute_true_label_logit(target_model, *nonmembers),
        ]
    )
    po = df.iloc[references.population]
    sc = build_feature_scaler(df.iloc[splits["members"] if scaler_rows is None else scaler_rows])
    zz = compute_true_label_logit(
        target_model,
        torch.from_numpy(sc.transform_features(po)),
        torch.from_numpy(po["Class"].to_numpy(copy=True)),
    )
    ix = np.concatenate([splits["members"], splits["nonmembers"]])
    return RmiaSignals(
        target_x=convert_logit_to_probability(zx),
        target_z=convert_logit_to_probability(zz),
        reference_x=convert_logit_to_probability(
            compute_reference_true_label_logits(references, df, ix)
        ),
        reference_z=convert_logit_to_probability(
            compute_reference_true_label_logits(references, df, references.population)
        ),
    )


def run_rmia_attack(
    target_model: nn.Module,
    members: tuple[torch.Tensor, torch.Tensor],
    nonmembers: tuple[torch.Tensor, torch.Tensor],
    df: pd.DataFrame,
    splits: dict[str, np.ndarray],
    references: ReferenceModelSet,
    offline_a: float,
    gamma: float,
    scaler_rows: np.ndarray | None = None,
) -> AttackOutput:
    if len(references.population) == 0:
        raise ValueError("RMIA needs references built with population_size > 0")
    im, y = stack_member_nonmember_labels(members, nonmembers)
    sg = collect_rmia_signals(
        target_model, members, nonmembers, df, splits, references, scaler_rows
    )
    return AttackOutput(scores=compute_offline_rmia_scores(sg, offline_a, gamma), is_member=im, y=y)

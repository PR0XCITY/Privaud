from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

EPS = 1e-12


@dataclass(frozen=True)
class AttackOutput:
    scores: np.ndarray
    is_member: np.ndarray
    y: np.ndarray


@torch.no_grad()
def compute_fraud_logit(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    model.eval()
    return model(x).double().numpy()


def compute_fraud_probability(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    return torch.sigmoid(torch.from_numpy(compute_fraud_logit(model, x))).numpy()


def compute_true_label_logit(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    z = compute_fraud_logit(model, x)
    return np.where(y.numpy().astype(bool), z, -z)


def compute_true_label_confidence(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    p = compute_fraud_probability(model, x)
    t = y.numpy().astype(bool)
    return np.where(t, p, 1.0 - p)


def convert_logit_to_probability(z: np.ndarray) -> np.ndarray:
    return torch.sigmoid(torch.from_numpy(np.asarray(z, dtype=np.float64))).numpy()


def compute_scaled_logit_score(p: np.ndarray, e: float = EPS) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=np.float64), e, 1.0 - e)
    return np.log(q) - np.log1p(-q)


@torch.no_grad()
def compute_per_sample_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    model.eval()
    z = model(x)
    return nn.functional.binary_cross_entropy_with_logits(z, y.float(), reduction="none").numpy()


def stack_member_nonmember_labels(
    mb: tuple[torch.Tensor, torch.Tensor], nm: tuple[torch.Tensor, torch.Tensor]
) -> tuple[np.ndarray, np.ndarray]:
    im = np.concatenate([np.ones(len(mb[1]), dtype=bool), np.zeros(len(nm[1]), dtype=bool)])
    y = np.concatenate([mb[1].numpy(), nm[1].numpy()]).astype(np.int64)
    return im, y

import numpy as np
import torch
from torch import nn

from privaud.attacks.scores import (
    AttackOutput,
    compute_true_label_logit,
    stack_member_nonmember_labels,
)


def run_loss_threshold_attack(
    target_model: nn.Module,
    members: tuple[torch.Tensor, torch.Tensor],
    nonmembers: tuple[torch.Tensor, torch.Tensor],
) -> AttackOutput:
    sm = compute_true_label_logit(target_model, *members)
    sn = compute_true_label_logit(target_model, *nonmembers)
    im, y = stack_member_nonmember_labels(members, nonmembers)
    return AttackOutput(scores=np.concatenate([sm, sn]), is_member=im, y=y)

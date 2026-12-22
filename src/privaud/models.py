from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import nn


class FraudMLP(nn.Module):
    def __init__(
        self,
        d: int = 30,
        hs: Sequence[int] = (64, 32),
        dr: float = 0.0,
        ng: int = 0,
    ) -> None:
        super().__init__()
        ls: list[nn.Module] = []
        w = d
        for h in hs:
            ls.append(nn.Linear(w, h))
            if ng > 0:
                ls.append(nn.GroupNorm(ng, h))
            ls.append(nn.ReLU())
            if dr > 0:
                ls.append(nn.Dropout(dr))
            w = h
        ls.append(nn.Linear(w, 1))
        self.net = nn.Sequential(*ls)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def build_fraud_mlp_from_config(cf: dict[str, Any]) -> FraudMLP:
    return FraudMLP(
        d=int(cf.get("input_dim", 30)),
        hs=tuple(cf.get("hidden", (64, 32))),
        dr=float(cf.get("dropout", 0.0)),
        ng=int(cf.get("group_norm_groups", 0)),
    )


def save_model_state_safetensors(m: nn.Module, p: Path | str) -> Path:
    q = Path(p)
    q.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().contiguous() for k, v in m.state_dict().items()}, str(q))
    return q


def load_fraud_mlp_safetensors(cf: dict[str, Any], p: Path | str) -> FraudMLP:
    m = build_fraud_mlp_from_config(cf)
    m.load_state_dict(load_file(str(p)))
    m.eval()
    return m

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from opacus import PrivacyEngine
from opacus.accountants.utils import get_noise_multiplier
from torch import nn
from torch.utils.data import DataLoader

from privaud.logs import get_structured_logger, log_structured_event
from privaud.models import build_fraud_mlp_from_config, save_model_state_safetensors
from privaud.train import TrainingOutcome, seed_everything_deterministically

lg = get_structured_logger("privaud.dp")

DEFAULT_ACCOUNTANT = "prv"


def format_epsilon_label(e: float) -> str:
    return "inf" if math.isinf(e) else f"{e:g}"


def validate_privacy_config(cfg: dict[str, Any]) -> None:
    e, d, c = float(cfg["epsilon"]), float(cfg["delta"]), float(cfg["max_grad_norm"])
    if math.isnan(e) or e <= 0:
        raise ValueError(f"epsilon must be positive, got {e}")
    if not 0 < d < 1:
        raise ValueError(f"delta must be in (0, 1), got {d}")
    if not math.isfinite(c) or c <= 0:
        raise ValueError(f"max_grad_norm must be positive and finite, got {c}")
    if float(cfg["pos_weight"]) <= 0:
        raise ValueError("pos_weight must be positive")


@lru_cache(maxsize=256)
def compute_noise_multiplier_for_budget(e: float, d: float, q: float, st: int, ac: str) -> float:
    if math.isinf(e):
        return 0.0
    return float(
        get_noise_multiplier(
            target_epsilon=e, target_delta=d, sample_rate=q, steps=st, accountant=ac
        )
    )


def train_private_mlp(
    cfg: dict[str, Any],
    loaders: tuple[DataLoader, dict[str, DataLoader]],
    seed: int,
) -> TrainingOutcome:
    validate_privacy_config(cfg)
    seed_everything_deterministically(seed)
    tl = loaders[0]
    e, d = float(cfg["epsilon"]), float(cfg["delta"])
    ep, ac = int(cfg["epochs"]), str(cfg.get("accountant", DEFAULT_ACCOUNTANT))
    q, st = 1.0 / len(tl), ep * len(tl)
    nm = compute_noise_multiplier_for_budget(e, d, q, st, ac)
    m = build_fraud_mlp_from_config(cfg)
    op = torch.optim.Adam(m.parameters(), lr=float(cfg["lr"]))
    pe = PrivacyEngine(accountant=ac)
    gm, op, dl = pe.make_private(
        module=m,
        optimizer=op,
        data_loader=tl,
        noise_multiplier=nm,
        max_grad_norm=float(cfg["max_grad_norm"]),
        poisson_sampling=True,
        noise_generator=torch.Generator().manual_seed(seed),
    )
    lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(cfg["pos_weight"])))
    hs: list[dict[str, float]] = []
    for i in range(1, ep + 1):
        gm.train()
        tt, nb = 0.0, 0
        for x, y in dl:
            op.zero_grad()
            ls = lf(gm(x), y)
            ls.backward()
            op.step()
            if len(y):
                tt += ls.item()
                nb += 1
        hs.append({"epoch": i, "train_weighted_loss": tt / max(nb, 1)})
    sp = math.inf if nm == 0 else float(pe.get_epsilon(d))
    r = build_fraud_mlp_from_config(cfg)
    r.load_state_dict({k.removeprefix("_module."): v for k, v in gm.state_dict().items()})
    r.eval()
    p = None
    if cfg.get("output_dir"):
        p = save_model_state_safetensors(
            r, Path(cfg["output_dir"]) / cfg["name"] / f"seed_{seed}.safetensors"
        )
    log_structured_event(
        lg,
        "private_mlp_trained",
        model=cfg.get("name"),
        seed=seed,
        target_epsilon=format_epsilon_label(e),
        spent_epsilon=round(sp, 5),
        delta=d,
        noise_multiplier=round(nm, 5),
        steps=st,
        sample_rate=round(q, 6),
    )
    return TrainingOutcome(
        model=r,
        path=p,
        best_epoch=ep,
        history=hs,
        privacy={"epsilon_spent": sp, "noise_multiplier": nm, "sample_rate": q, "steps": st},
    )

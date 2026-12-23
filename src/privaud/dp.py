import copy
import math
from pathlib import Path
from typing import Any

import torch
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator
from torch import nn
from torch.utils.data import DataLoader

from privaud.logs import get_structured_logger, log_structured_event
from privaud.models import build_fraud_mlp_from_config, save_model_state_safetensors
from privaud.train import (
    TrainingOutcome,
    seed_everything_deterministically,
    train_nonprivate_mlp,
)

lg = get_structured_logger("privaud.dp")

EPSILON_TOLERANCE = 0.05


def format_epsilon_label(e: float) -> str:
    return "inf" if math.isinf(e) else f"{e:g}"


def validate_privacy_settings(e: float, d: float, c: float, w: float) -> None:
    if math.isnan(e) or e <= 0:
        raise ValueError(f"target_epsilon must be positive, got {e}")
    if not 0 < d < 1:
        raise ValueError(f"delta must be in (0, 1), got {d}")
    if not math.isfinite(c) or c <= 0:
        raise ValueError(f"max_grad_norm must be positive and finite, got {c}")
    if not math.isfinite(w) or w <= 0:
        raise ValueError(f"pos_weight must be positive and finite, got {w}")


def check_spent_epsilon_close_to_target(sp: float, e: float) -> None:
    if not math.isfinite(sp) or abs(sp - e) > EPSILON_TOLERANCE * e:
        raise RuntimeError(f"spent epsilon {sp} is not within 5% of target {e}")


def make_module_dp_compatible(m: nn.Module) -> nn.Module:
    if ModuleValidator.validate(m, strict=False):
        m = ModuleValidator.fix(m)
        ModuleValidator.validate(m, strict=True)
    return m


def strip_module_prefix_from_state(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.removeprefix("_module."): v for k, v in sd.items()}


def train_dp_mlp(
    cfg: dict[str, Any],
    loaders: tuple[DataLoader, dict[str, DataLoader]],
    seed: int,
    target_epsilon: float,
) -> TrainingOutcome:
    e, d = float(target_epsilon), float(cfg["delta"])
    c, w = float(cfg["max_grad_norm"]), float(cfg["pos_weight"])
    validate_privacy_settings(e, d, c, w)
    if math.isinf(e):
        o = train_nonprivate_mlp(cfg, loaders, seed)
        o.epsilon_spent = math.inf
        return o
    seed_everything_deterministically(seed)
    tl, ep = loaders[0], int(cfg["epochs"])
    m = make_module_dp_compatible(build_fraud_mlp_from_config(cfg))
    r = copy.deepcopy(m)
    pe = PrivacyEngine()
    gm, op, dl = pe.make_private_with_epsilon(
        module=m,
        optimizer=torch.optim.Adam(m.parameters(), lr=float(cfg["lr"])),
        data_loader=tl,
        target_epsilon=e,
        target_delta=d,
        epochs=ep,
        max_grad_norm=c,
        poisson_sampling=True,
        noise_generator=torch.Generator().manual_seed(seed),
    )
    lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(w, dtype=torch.float32))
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
    sp = float(pe.get_epsilon(d))
    log_structured_event(
        lg,
        "dp_mlp_trained",
        model=cfg.get("name"),
        seed=seed,
        target_epsilon=e,
        spent_epsilon=round(sp, 5),
        delta=d,
        noise_multiplier=round(float(op.noise_multiplier), 5),
        max_grad_norm=c,
        lr=float(cfg["lr"]),
        steps=ep * len(dl),
    )
    check_spent_epsilon_close_to_target(sp, e)
    r.load_state_dict(strip_module_prefix_from_state(gm.state_dict()))
    r.eval()
    p = None
    if cfg.get("output_dir"):
        p = save_model_state_safetensors(
            r, Path(cfg["output_dir"]) / cfg["name"] / f"seed_{seed}.safetensors"
        )
    return TrainingOutcome(model=r, path=p, best_epoch=ep, history=hs, epsilon_spent=sp)

import copy
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader

from privaud.data import FEATURE_COLUMNS, apply_amount_log_transform
from privaud.logs import get_structured_logger, log_structured_event
from privaud.models import build_fraud_mlp_from_config, save_model_state_safetensors

lg = get_structured_logger("privaud.train")


@dataclass
class TrainingOutcome:
    model: Any
    path: Path | None
    best_epoch: int
    history: list[dict[str, float]] = field(default_factory=list)
    privacy: dict[str, float] = field(default_factory=dict)


def seed_everything_deterministically(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    os.environ["PYTHONHASHSEED"] = str(s)
    torch.use_deterministic_algorithms(True)


def collect_loader_labels(dl: DataLoader) -> np.ndarray:
    return dl.dataset.tensors[1].numpy()


def compute_positive_class_weight(y: np.ndarray) -> float:
    n1 = float(y.sum())
    if n1 == 0:
        raise ValueError("training labels contain no positive (fraud) rows")
    return (len(y) - n1) / n1


@torch.no_grad()
def predict_mlp_logits(m: nn.Module, dl: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    m.eval()
    zs, ys = [], []
    for x, y in dl:
        zs.append(m(x))
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(zs).numpy()


def predict_mlp_probabilities(m: nn.Module, dl: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    y, z = predict_mlp_logits(m, dl)
    return y, 1.0 / (1.0 + np.exp(-z.astype(np.float64)))


@torch.no_grad()
def compute_mean_unweighted_bce(m: nn.Module, dl: DataLoader) -> float:
    y, z = predict_mlp_logits(m, dl)
    return float(
        nn.functional.binary_cross_entropy_with_logits(torch.from_numpy(z), torch.from_numpy(y))
    )


def compute_mean_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    q = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())


def train_nonprivate_mlp(
    cfg: dict[str, Any],
    loaders: tuple[DataLoader, dict[str, DataLoader]],
    seed: int,
) -> TrainingOutcome:
    seed_everything_deterministically(seed)
    tl, el = loaders
    m = build_fraud_mlp_from_config(cfg)
    pw = compute_positive_class_weight(collect_loader_labels(tl))
    lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, dtype=torch.float32))
    op = torch.optim.Adam(
        m.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 0.0))
    )
    es = cfg.get("early_stopping") or {}
    pa = int(es["patience"]) if es else 0
    bs, be, bv, wt = None, 0, -1.0, 0
    hs: list[dict[str, float]] = []
    for e in range(1, int(cfg["epochs"]) + 1):
        m.train()
        tt, nb = 0.0, 0
        for x, y in tl:
            op.zero_grad()
            ls = lf(m(x), y)
            ls.backward()
            op.step()
            tt += ls.item()
            nb += 1
        vy, vp = predict_mlp_probabilities(m, el["validation"])
        va = float(average_precision_score(vy, vp))
        hs.append({"epoch": e, "train_weighted_loss": tt / max(nb, 1), "val_auprc": va})
        if pa:
            if va > bv:
                bv, be, wt = va, e, 0
                bs = copy.deepcopy(m.state_dict())
            else:
                wt += 1
                if wt >= pa:
                    break
        else:
            be = e
    if pa and bs is not None:
        m.load_state_dict(bs)
    m.eval()
    p = None
    if cfg.get("output_dir"):
        p = save_model_state_safetensors(
            m, Path(cfg["output_dir"]) / cfg["name"] / f"seed_{seed}.safetensors"
        )
    log_structured_event(
        lg,
        "mlp_trained",
        model=cfg.get("name"),
        seed=seed,
        epochs_run=len(hs),
        best_epoch=be,
        pos_weight=round(pw, 3),
        final_val_auprc=round(hs[-1]["val_auprc"], 5),
    )
    return TrainingOutcome(model=m, path=p, best_epoch=be, history=hs)


def build_tree_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    return apply_amount_log_transform(df).astype(np.float32)


def train_xgboost_reference(
    cfg: dict[str, Any],
    df: pd.DataFrame,
    splits: dict[str, np.ndarray],
    seed: int,
) -> TrainingOutcome:
    seed_everything_deterministically(seed)
    tr, va = df.iloc[splits["members"]], df.iloc[splits["validation"]]
    y = tr["Class"].to_numpy()
    sw = compute_positive_class_weight(y)
    pr = dict(cfg.get("params", {}))
    m = xgb.XGBClassifier(
        **pr,
        scale_pos_weight=sw,
        eval_metric="aucpr",
        early_stopping_rounds=cfg.get("early_stopping_rounds"),
        random_state=seed,
    )
    m.fit(
        build_tree_feature_matrix(tr),
        y,
        eval_set=[(build_tree_feature_matrix(va), va["Class"].to_numpy())],
        verbose=False,
    )
    be = int(getattr(m, "best_iteration", pr.get("n_estimators", 0)) or 0)
    p = None
    if cfg.get("output_dir"):
        p = Path(cfg["output_dir"]) / cfg["name"] / f"seed_{seed}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        m.save_model(p)
    log_structured_event(
        lg,
        "xgboost_trained",
        model=cfg.get("name"),
        seed=seed,
        best_iteration=be,
        scale_pos_weight=round(sw, 3),
        features=len(FEATURE_COLUMNS),
    )
    return TrainingOutcome(model=m, path=p, best_epoch=be)


def predict_xgboost_probabilities(m: xgb.XGBClassifier, df: pd.DataFrame) -> np.ndarray:
    return m.predict_proba(build_tree_feature_matrix(df))[:, 1].astype(np.float64)

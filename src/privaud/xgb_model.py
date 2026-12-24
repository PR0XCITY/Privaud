from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader

from privaud.logs import get_structured_logger, log_structured_event
from privaud.models import load_fraud_mlp_safetensors, save_model_state_safetensors
from privaud.train import (
    TrainingOutcome,
    collect_loader_labels,
    compute_positive_class_weight,
    seed_everything_deterministically,
    train_nonprivate_mlp,
)

lg = get_structured_logger("privaud.xgb")

XGBOOST_KIND = "xgboost"


class XgboostLogitModel(nn.Module):
    def __init__(self, bo: xgb.Booster) -> None:
        super().__init__()
        self.booster = bo

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.booster.inplace_predict(x.numpy(), predict_type="margin")
        return torch.from_numpy(np.asarray(z, dtype=np.float32))


def is_xgboost_recipe(tc: dict[str, Any]) -> bool:
    return tc.get("kind") == XGBOOST_KIND


def get_model_file_suffix(tc: dict[str, Any]) -> str:
    return ".ubj" if is_xgboost_recipe(tc) else ".safetensors"


def fit_xgboost_on_loader(
    pr: dict[str, Any], tl: DataLoader, seed: int
) -> tuple[xgb.XGBClassifier, float]:
    seed_everything_deterministically(seed)
    y = collect_loader_labels(tl)
    w = compute_positive_class_weight(y)
    m = xgb.XGBClassifier(**pr, scale_pos_weight=w, random_state=seed)
    m.fit(tl.dataset.tensors[0].numpy(), y.astype(np.int64), verbose=False)
    return m, w


def save_target_model(m: nn.Module, p: Path | str) -> Path:
    q = Path(p)
    if not isinstance(m, XgboostLogitModel):
        return save_model_state_safetensors(m, q)
    q.parent.mkdir(parents=True, exist_ok=True)
    m.booster.save_model(q)
    return q


def load_target_model(tc: dict[str, Any], p: Path | str) -> nn.Module:
    if not is_xgboost_recipe(tc):
        return load_fraud_mlp_safetensors(tc, p)
    b = xgb.Booster()
    b.load_model(p)
    b.set_param({"nthread": int(tc["params"].get("n_jobs", 1))})
    return XgboostLogitModel(b)


def train_nonprivate_model(
    cfg: dict[str, Any], loaders: tuple[DataLoader, dict[str, DataLoader]], seed: int
) -> TrainingOutcome:
    if not is_xgboost_recipe(cfg):
        return train_nonprivate_mlp(cfg, loaders, seed)
    c, w = fit_xgboost_on_loader(cfg["params"], loaders[0], seed)
    m = XgboostLogitModel(c.get_booster())
    p = None
    if cfg.get("output_dir"):
        p = save_target_model(m, Path(cfg["output_dir"]) / cfg["name"] / f"seed_{seed}.ubj")
    log_structured_event(
        lg, "xgboost_target_trained", model=cfg.get("name"), seed=seed, scale_pos_weight=round(w, 3)
    )
    return TrainingOutcome(model=m, path=p, best_epoch=int(cfg["params"]["n_estimators"]))


def evaluate_tuning_settings(
    tg: dict[str, Any], loaders: tuple[DataLoader, dict[str, DataLoader]], seed: int
) -> list[dict[str, Any]]:
    x, y = loaders[1]["validation"].dataset.tensors
    ns = [int(n) for n in tg["n_estimators"]]
    rs = []
    for d in tg["max_depth"]:
        for r in tg["learning_rate"]:
            pr = {**tg["params"], "max_depth": d, "learning_rate": r, "n_estimators": max(ns)}
            m, _ = fit_xgboost_on_loader(pr, loaders[0], seed)
            for n in ns:
                p = m.predict_proba(x.numpy(), iteration_range=(0, n))[:, 1]
                rs.append(
                    {
                        "max_depth": d,
                        "learning_rate": r,
                        "n_estimators": n,
                        "seed": seed,
                        "val_auprc": float(average_precision_score(y.numpy(), p)),
                    }
                )
    return rs


def summarise_tuning(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby(["max_depth", "learning_rate", "n_estimators"])["val_auprc"]
    o = g.agg(["mean", "std", "count"])
    o.columns = ["val_auprc_mean", "val_auprc_std", "n_seeds"]
    return o.reset_index().sort_values("val_auprc_mean", ascending=False, ignore_index=True)

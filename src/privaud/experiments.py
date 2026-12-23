from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from privaud.data import build_membership_splits, load_raw_dataset, make_torch_dataloaders
from privaud.dp import format_epsilon_label, train_dp_mlp
from privaud.metrics import aggregate_over_seeds, compute_utility_metrics
from privaud.train import predict_mlp_probabilities

UTILITY_KEYS = ("auprc", "roc_auc", "fraud_recall_at_1pct_fpr")


def build_dp_loaders(
    df: pd.DataFrame, cf: dict[str, Any], sc: dict[str, Any], s: int
) -> tuple[Any, dict[str, Any]]:
    sp = build_membership_splits(
        df,
        s,
        tf=sc["target_fraction"],
        mf=sc["member_fraction"],
        vf=sc["validation_fraction"],
        od=None,
    )
    tl, el, _ = make_torch_dataloaders(df, sp, bs=int(cf["batch_size"]), seed=s)
    return tl, el


def evaluate_dp_utility(
    df: pd.DataFrame, cf: dict[str, Any], sc: dict[str, Any], s: int, e: float
) -> dict[str, Any]:
    ld = build_dp_loaders(df, cf, sc, s)
    o = train_dp_mlp({**cf, "name": f"eps_{format_epsilon_label(e)}"}, ld, s, e)
    u = compute_utility_metrics(*predict_mlp_probabilities(o.model, ld[1]["nonmembers"]))
    return {
        "epsilon_target": e,
        "seed": s,
        "epsilon_spent": o.epsilon_spent,
        **{k: u[k] for k in UTILITY_KEYS},
    }


def evaluate_sweep_setting_on_validation(
    df: pd.DataFrame, cf: dict[str, Any], sc: dict[str, Any], s: int, e: float
) -> dict[str, Any]:
    tl, el = build_dp_loaders(df, cf, sc, s)
    va = {"validation": el["validation"]}
    o = train_dp_mlp({**cf, "output_dir": None}, (tl, va), s, e)
    y, p = predict_mlp_probabilities(o.model, va["validation"])
    return {
        "max_grad_norm": cf["max_grad_norm"],
        "lr": cf["lr"],
        "seed": s,
        "val_auprc": float(average_precision_score(y, p)),
    }


def run_dp_job_in_worker(
    dp: Path, cf: dict[str, Any], sc: dict[str, Any], s: int, e: float, sw: bool
) -> dict[str, Any]:
    torch.set_num_threads(1)
    df = load_raw_dataset(dp)
    if sw:
        return evaluate_sweep_setting_on_validation(df, cf, sc, s, e)
    return evaluate_dp_utility(df, cf, sc, s, e)


def run_dp_jobs_in_parallel(
    dp: Path, sc: dict[str, Any], js: list[tuple[dict[str, Any], int, float]], sw: bool, nw: int
) -> pd.DataFrame:
    with ProcessPoolExecutor(max_workers=min(nw, len(js))) as ex:
        fs = [ex.submit(run_dp_job_in_worker, dp, c, sc, s, e, sw) for c, s, e in js]
        return pd.DataFrame([f.result() for f in fs])


def summarise_dp_utility(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for e, g in df.groupby("epsilon_target", sort=False):
        a = aggregate_over_seeds(g[list(UTILITY_KEYS)].to_dict("records"))
        rw: dict[str, Any] = {
            "epsilon_target": e,
            "epsilon_spent": g["epsilon_spent"].max(),
            "n_seeds": len(g),
        }
        for k in UTILITY_KEYS:
            rw[f"{k}_mean"], rw[f"{k}_std"] = a[k]["mean"], a[k]["std"]
        out.append(rw)
    return pd.DataFrame(out)


def summarise_dp_sweep(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["max_grad_norm", "lr"])["val_auprc"].agg(["mean", "std", "count"])
    g.columns = ["val_auprc_mean", "val_auprc_std", "n_seeds"]
    return g.reset_index().sort_values("val_auprc_mean", ascending=False, ignore_index=True)

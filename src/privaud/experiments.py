import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from privaud.attacks.evaluate import evaluate_attack
from privaud.attacks.loss_threshold import run_loss_threshold_attack
from privaud.attacks.shadow import fit_shadow_attack, run_shadow_attack
from privaud.data import build_membership_splits, load_raw_dataset, make_torch_dataloaders
from privaud.dp import format_epsilon_label, train_private_mlp
from privaud.logs import get_structured_logger, log_structured_event
from privaud.metrics import compute_utility_metrics
from privaud.train import compute_mean_unweighted_bce, predict_mlp_probabilities

lg = get_structured_logger("privaud.experiments")


def load_yaml_config(p: Path | str) -> dict[str, Any]:
    with Path(p).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_quick_dp_overrides(cf: dict[str, Any]) -> dict[str, Any]:
    q = cf["quick"]
    return {
        **cf,
        "seeds": q["seeds"],
        "epsilons": q["epsilons"],
        "model": {**cf["model"], "epochs": min(cf["model"]["epochs"], q["max_epochs"])},
        "shadow": {**cf["shadow"], "num_shadows": q["num_shadows"]},
    }


def build_private_target_config(cf: dict[str, Any], e: float) -> dict[str, Any]:
    return {
        **cf["model"],
        **cf["privacy"],
        "epsilon": float(e),
        "name": f"dp_eps_{format_epsilon_label(float(e))}",
    }


def evaluate_private_setting(
    df: pd.DataFrame, s: int, e: float, cf: dict[str, Any], sc: dict[str, Any], rt: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t0 = time.perf_counter()
    sp = build_membership_splits(
        df,
        s,
        tf=sc["target_fraction"],
        mf=sc["member_fraction"],
        vf=sc["validation_fraction"],
        od=None,
    )
    bs = int(cf["model"]["batch_size"])
    tc = build_private_target_config(cf, e)
    tl, el, _ = make_torch_dataloaders(df, sp, bs=bs, seed=s)
    o = train_private_mlp({**tc, "output_dir": str(rt / cf["output_dir"])}, (tl, el), s)
    y, p = predict_mlp_probabilities(o.model, el["nonmembers"])
    tr = compute_mean_unweighted_bce(o.model, el["members"])
    te = compute_mean_unweighted_bce(o.model, el["nonmembers"])
    k = {"epsilon": float(e), "seed": s}
    ut = {
        **k,
        **compute_utility_metrics(y, p),
        "train_loss": tr,
        "test_loss": te,
        "loss_gap": te - tr,
        "epsilon_spent": o.privacy["epsilon_spent"],
        "noise_multiplier": o.privacy["noise_multiplier"],
    }
    mb, nm = el["members"].dataset.tensors, el["nonmembers"].dataset.tensors
    at = []
    for a in cf["attacks"]:
        if a == "loss_threshold":
            r = run_loss_threshold_attack(o.model, mb, nm)
        elif a == "shadow":
            fa = fit_shadow_attack(
                tc, {**cf["shadow"], "batch_size": bs}, df, sp, s, rt / cf["shadow_cache_dir"]
            )
            r = run_shadow_attack(o.model, mb, nm, fa)
        else:
            raise ValueError(f"unknown attack {a}")
        v = evaluate_attack(r.scores, r.is_member, r.y, float(cf["min_expected_false_positives"]))
        at.append({**k, "attack": a, **v})
    log_structured_event(
        lg,
        "dp_target_evaluated",
        epsilon=format_epsilon_label(float(e)),
        seed=s,
        auprc=round(ut["auprc"], 5),
        seconds=round(time.perf_counter() - t0, 1),
    )
    return ut, at


def run_setting_in_worker_process(
    s: int, e: float, cf: dict[str, Any], dc: dict[str, Any], rt: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    torch.set_num_threads(1)
    return evaluate_private_setting(load_raw_dataset(rt / dc["path"]), s, e, cf, dc["splits"], rt)


def run_dp_sweep_over_seeds(
    cf: dict[str, Any], dc: dict[str, Any], rt: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = [(s, float(e)) for e in cf["epsilons"] for s in cf["seeds"]]
    with ProcessPoolExecutor(max_workers=min(int(cf["workers"]), len(g))) as ex:
        fs = [ex.submit(run_setting_in_worker_process, s, e, cf, dc, rt) for s, e in g]
        rs = [f.result() for f in fs]
    return pd.DataFrame([u for u, _ in rs]), pd.DataFrame([r for _, a in rs for r in a])


def summarise_mean_and_std(df: pd.DataFrame, gs: list[str]) -> pd.DataFrame:
    ks = [c for c in df.columns if c not in (*gs, "seed")]
    out = []
    for g, d in df.groupby(gs, sort=False):
        rw: dict[str, Any] = {**dict(zip(gs, g, strict=True)), "n_seeds": len(d)}
        for k in ks:
            a = d[k].to_numpy(dtype=np.float64)
            fi = bool(np.isfinite(a).all())
            rw[f"{k}_mean"] = float(a.mean())
            rw[f"{k}_std"] = float(a.std(ddof=1)) if len(a) > 1 and fi else math.nan
        out.append(rw)
    return pd.DataFrame(out)

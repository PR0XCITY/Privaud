import hashlib
import json
import logging
import math
import os
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import average_precision_score
from torch import nn

from privaud.attacks.evaluate import evaluate_attack
from privaud.attacks.lira import run_lira_attack
from privaud.attacks.loss_threshold import run_loss_threshold_attack
from privaud.attacks.rmia import run_rmia_attack
from privaud.attacks.scores import AttackOutput
from privaud.attacks.shadow import (
    build_shared_reference_config,
    fit_shadow_attack,
    run_shadow_attack,
    train_or_load_reference_models,
)
from privaud.data import (
    build_membership_splits,
    load_data_config,
    load_raw_dataset,
    make_torch_dataloaders,
)
from privaud.dp import format_epsilon_label, train_dp_mlp
from privaud.logs import get_structured_logger, log_structured_event
from privaud.metrics import aggregate_over_seeds, compute_utility_metrics
from privaud.train import predict_mlp_probabilities
from privaud.xgb_model import get_model_file_suffix, load_target_model, train_nonprivate_model

lg = get_structured_logger("privaud.experiments")

UTILITY_KEYS = ("auprc", "roc_auc", "fraud_recall_at_1pct_fpr")
GRID_KEYS = ("seed", "target", "attack")
GRID_ID_COLUMNS = (*GRID_KEYS, "epsilon", "num_references", "config_hash")
DP_RECIPE_KEYS = (
    "hidden",
    "dropout",
    "lr",
    "epochs",
    "delta",
    "max_grad_norm",
    "pos_weight",
)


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


def load_yaml_config(p: Path) -> dict[str, Any]:
    with p.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_grid_config(p: Path, root: Path, quick: bool = False) -> dict[str, Any]:
    cf = load_yaml_config(p)
    q = cf.pop("quick", {})
    if quick:
        cf.update(q)
    for k in ("data_config", "grid_csv", "scores_dir", "figures_dir", "tables_dir"):
        cf[k] = root / cf[k]
    cf["findings_path"] = root / cf["findings_path"]
    cf["baselines"] = load_yaml_config(root / cf["baselines_config"])
    cf["dp"] = load_yaml_config(root / cf["dp_config"])
    cf["xgb"] = load_yaml_config(root / cf["xgb_config"])
    cf["attack_settings"] = load_yaml_config(root / cf["attacks_config"])
    cf["attack_settings"]["references"]["num_references"] = int(cf["num_references"])
    cf["splits"] = load_data_config(cf["data_config"])["splits"]
    cf["data_path"] = root / load_data_config(cf["data_config"])["path"]
    cf["baselines"]["output_dir"] = str(root / cf["baselines"]["output_dir"])
    cf["dp"]["output_dir"] = str(root / cf["dp"]["output_dir"])
    cf["xgb"]["output_dir"] = str(root / cf["xgb"]["output_dir"])
    cf["reference_dir"] = root / cf["attack_settings"]["shadow_cache_dir"]
    return cf


def build_dp_target_name(e: float) -> str:
    return f"dp_eps_{format_epsilon_label(e)}"


def expand_grid_targets(cf: dict[str, Any]) -> list[dict[str, Any]]:
    ts = []
    for n in cf["targets"]:
        if n != "dp":
            b = cf["xgb"] if n in cf["xgb"]["variants"] else cf["baselines"]
            ts.append(
                {
                    "target": n,
                    "epsilon": None,
                    "recipe": {**b["variants"][n], "name": n},
                    "batch_size": int(b["batch_size"]),
                    "output_dir": b["output_dir"],
                }
            )
            continue
        d = cf["dp"]
        for e in cf["epsilons"]:
            rc = {k: d[k] for k in DP_RECIPE_KEYS}
            ts.append(
                {
                    "target": build_dp_target_name(float(e)),
                    "epsilon": float(e),
                    "recipe": {**rc, "name": f"eps_{format_epsilon_label(float(e))}"},
                    "batch_size": int(d["batch_size"]),
                    "output_dir": d["output_dir"],
                }
            )
    return ts


def compute_grid_config_hash(cf: dict[str, Any], t: dict[str, Any]) -> str:
    ac = cf["attack_settings"]
    k = {
        "recipe": t["recipe"],
        "epsilon": t["epsilon"],
        "batch_size": t["batch_size"],
        "splits": {a: b for a, b in cf["splits"].items() if a != "output_dir"},
        "attacks": {a: ac[a] for a in ("shadow", "references", "lira", "rmia")},
        "min_expected_false_positives": ac["min_expected_false_positives"],
    }
    return hashlib.sha256(json.dumps(k, sort_keys=True).encode()).hexdigest()[:12]


def read_grid_rows(p: Path) -> pd.DataFrame:
    return pd.read_csv(p) if p.is_file() else pd.DataFrame(columns=list(GRID_ID_COLUMNS))


def append_grid_rows_atomically(p: Path, rows: list[dict[str, Any]]) -> None:
    n = pd.DataFrame(rows)
    if p.is_file():
        n = pd.concat([read_grid_rows(p), n], ignore_index=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_suffix(".tmp")
    with q.open("w", encoding="utf-8", newline="") as f:
        n.to_csv(f, index=False)
        f.flush()
        os.fsync(f.fileno())
    q.replace(p)


def list_pending_grid_jobs(cf: dict[str, Any]) -> list[tuple[int, dict[str, Any], list[str]]]:
    d = read_grid_rows(cf["grid_csv"])
    dn = {(int(s), t, a): h for s, t, a, h in d[[*GRID_KEYS, "config_hash"]].to_numpy()}
    js = []
    for s in cf["seeds"]:
        for t in expand_grid_targets(cf):
            h = compute_grid_config_hash(cf, t)
            ks = {a: (int(s), t["target"], a) for a in cf["attacks"]}
            for k in ks.values():
                if k in dn and dn[k] != h:
                    raise ValueError(
                        f"{cf['grid_csv']} has rows for {k} from a different configuration; "
                        "move the file away before running with changed settings"
                    )
            m = [a for a, k in ks.items() if k not in dn]
            if m:
                js.append((int(s), t, m))
    return js


def build_target_model_path(t: dict[str, Any], s: int) -> Path:
    r = t["recipe"]
    return Path(t["output_dir"]) / r["name"] / f"seed_{s}{get_model_file_suffix(r)}"


def load_or_train_grid_target(t: dict[str, Any], ld: tuple[Any, dict[str, Any]], s: int) -> Any:
    p = build_target_model_path(t, s)
    if p.is_file():
        return load_target_model(t["recipe"], p)
    rc = {**t["recipe"], "output_dir": t["output_dir"]}
    if t["epsilon"] is None:
        return train_nonprivate_model(rc, ld, s).model
    return train_dp_mlp(rc, ld, s, t["epsilon"]).model


def iterate_attack_outputs(
    cf: dict[str, Any],
    t: dict[str, Any],
    ats: list[str],
    df: pd.DataFrame,
    sp: dict[str, np.ndarray],
    m: nn.Module,
    el: dict[str, Any],
    s: int,
) -> Iterator[tuple[str, AttackOutput]]:
    mb, nm = el["members"].dataset.tensors, el["nonmembers"].dataset.tensors
    ac = cf["attack_settings"]
    rc = build_shared_reference_config(ac, t["batch_size"])
    ra = (t["recipe"], rc, df, sp, s, cf["reference_dir"], t["epsilon"])
    rs = train_or_load_reference_models(*ra) if {"lira", "rmia"} & set(ats) else None
    for a in ats:
        if a == "loss_threshold":
            o = run_loss_threshold_attack(m, mb, nm)
        elif a == "shadow":
            o = run_shadow_attack(m, mb, nm, fit_shadow_attack(*ra))
        elif a == "lira":
            o = run_lira_attack(m, mb, nm, df, sp, rs, ac["lira"]["variance"])
        elif a == "rmia":
            g = ac["rmia"]
            o = run_rmia_attack(m, mb, nm, df, sp, rs, float(g["offline_a"]), float(g["gamma"]))
        else:
            raise ValueError(f"unknown attack {a}")
        yield a, o


def save_attack_scores(cf: dict[str, Any], n: str, a: str, s: int, o: AttackOutput) -> None:
    d = Path(cf["scores_dir"])
    d.mkdir(parents=True, exist_ok=True)
    q = d / f"tmp_{n}_{a}_{s}.npz"
    np.savez_compressed(q, scores=o.scores, is_member=o.is_member, y=o.y)
    q.replace(d / f"{n}_{a}_seed{s}.npz")


def run_grid_job(
    cf: dict[str, Any], s: int, t: dict[str, Any], ats: list[str]
) -> list[dict[str, Any]]:
    t0 = time.perf_counter()
    n = t["target"]
    log_structured_event(lg, "grid_job_started", seed=s, target=n, attacks=ats)
    df = load_raw_dataset(cf["data_path"])
    sc = cf["splits"]
    sp = build_membership_splits(
        df,
        s,
        tf=sc["target_fraction"],
        mf=sc["member_fraction"],
        vf=sc["validation_fraction"],
        od=None,
    )
    tl, el, _ = make_torch_dataloaders(df, sp, bs=t["batch_size"], seed=s)
    m = load_or_train_grid_target(t, (tl, el), s)
    u = compute_utility_metrics(*predict_mlp_probabilities(m, el["nonmembers"]))
    me = float(cf["attack_settings"]["min_expected_false_positives"])
    rows = []
    for a, o in iterate_attack_outputs(cf, t, ats, df, sp, m, el, s):
        if n == cf["roc_target"]:
            save_attack_scores(cf, n, a, s, o)
        rows.append(
            {
                "seed": s,
                "target": n,
                "attack": a,
                "epsilon": t["epsilon"],
                "num_references": int(cf["num_references"]),
                "config_hash": compute_grid_config_hash(cf, t),
                **{f"utility_{k}": u[k] for k in UTILITY_KEYS},
                **evaluate_attack(o.scores, o.is_member, o.y, me),
            }
        )
    log_structured_event(
        lg, "grid_job_finished", seed=s, target=n, seconds=round(time.perf_counter() - t0, 1)
    )
    return rows


def limit_worker_to_one_thread() -> None:
    torch.set_num_threads(1)


def run_experiment_grid(cf: dict[str, Any]) -> pd.DataFrame:
    js = list_pending_grid_jobs(cf)
    nj, t0, fl = len(js), time.perf_counter(), []
    log_structured_event(lg, "grid_started", pending_jobs=nj, workers=int(cf["workers"]))
    if int(cf["workers"]) <= 1:
        for s, t, a in js:
            append_grid_rows_atomically(cf["grid_csv"], run_grid_job(cf, s, t, a))
        return read_grid_rows(cf["grid_csv"])
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    with ProcessPoolExecutor(
        max_workers=max(1, min(int(cf["workers"]), nj)), initializer=limit_worker_to_one_thread
    ) as ex:
        fs = {ex.submit(run_grid_job, cf, s, t, a): (s, t["target"]) for s, t, a in js}
        for i, f in enumerate(as_completed(fs), 1):
            s, n = fs[f]
            try:
                append_grid_rows_atomically(cf["grid_csv"], f.result())
            except Exception as e:
                fl.append((s, n))
                log_structured_event(
                    lg, "grid_job_failed", logging.ERROR, seed=s, target=n, error=repr(e)
                )
                continue
            log_structured_event(
                lg,
                "grid_progress",
                seed=s,
                target=n,
                done=i,
                total=nj,
                elapsed_seconds=round(time.perf_counter() - t0, 1),
            )
    if fl:
        raise RuntimeError(f"{len(fl)} grid jobs failed, rerun the same command to resume: {fl}")
    log_structured_event(lg, "grid_finished", rows=len(read_grid_rows(cf["grid_csv"])))
    return read_grid_rows(cf["grid_csv"])


def load_grid_results(p: Path) -> pd.DataFrame:
    if not p.is_file():
        raise FileNotFoundError(f"no grid results at {p}; run scripts/run_grid.py first")
    return read_grid_rows(p)


def order_grid_targets(g: pd.DataFrame) -> list[str]:
    d = g.drop_duplicates("target")
    b = sorted(d.loc[d["epsilon"].isna(), "target"])
    e = d[d["epsilon"].notna()].sort_values("epsilon", ascending=False)["target"]
    return [*b, *e]


def summarise_grid_metric(g: pd.DataFrame, t: str, a: str, k: str) -> tuple[float, float]:
    v = g.loc[(g["target"] == t) & (g["attack"] == a), k].to_numpy(dtype=np.float64)
    if len(v) == 0:
        return math.nan, math.nan
    r = aggregate_over_seeds([{k: float(x)} for x in v])[k]
    return r["mean"], r["std"]


def collect_target_utility(g: pd.DataFrame) -> pd.DataFrame:
    ks = [f"utility_{k}" for k in UTILITY_KEYS]
    return g.drop_duplicates(["seed", "target"])[["seed", "target", "epsilon", *ks]]

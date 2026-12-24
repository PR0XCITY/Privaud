import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from torch import nn

from privaud.attacks.evaluate import evaluate_attack
from privaud.attacks.lira import compute_offline_lira_scores
from privaud.attacks.rmia import RmiaSignals, collect_rmia_signals, compute_offline_rmia_scores
from privaud.attacks.scores import stack_member_nonmember_labels
from privaud.attacks.shadow import ReferenceModelSet, compute_reference_true_label_logits
from privaud.data import build_feature_scaler, load_raw_dataset, make_torch_dataloaders
from privaud.experiments import (
    append_grid_rows_atomically,
    build_target_model_path,
    expand_grid_targets,
    limit_worker_to_one_thread,
    load_yaml_config,
    read_grid_rows,
)
from privaud.logs import get_structured_logger, log_structured_event
from privaud.vulnerability import (
    build_target_splits,
    load_cached_reference_models,
    save_arrays_atomically,
)
from privaud.xgb_model import load_target_model

lg = get_structured_logger("privaud.output_modes")

METRICS = ("auc", "tpr_at_0.1pct_fpr", "tpr_at_1pct_fpr")
SUBSETS = ("overall", "fraud", "normal")
TARGET_ORDER = ("mlp_plain", "xgb_target", "xgb_deep", "dp_eps_10")
OUTPUT_ORDER = ("full", "rounded", "label_only")


def load_output_modes_config(p: Path, root: Path, quick: bool = False) -> dict[str, Any]:
    cf = load_yaml_config(p)
    q = cf.pop("quick", {})
    if quick:
        cf.update(q)
    for k in ("rows_csv", "scores_dir", "summary_dir"):
        cf[k] = root / cf[k]
    return cf


def round_probabilities(p: np.ndarray, d: int) -> np.ndarray:
    return np.round(p, d)


def convert_rounded_probability_to_logit(p: np.ndarray, d: int) -> np.ndarray:
    h = 0.5 * 10.0**-d
    return logit(np.clip(p, h, 1.0 - h))


def round_rmia_signals(g: RmiaSignals, d: int) -> RmiaSignals:
    return RmiaSignals(
        round_probabilities(g.target_x, d),
        round_probabilities(g.target_z, d),
        round_probabilities(g.reference_x, d),
        round_probabilities(g.reference_z, d),
    )


@torch.no_grad()
def compute_label_only_scores(
    m: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    sg: float,
    n: int,
    sd: int,
    th: float = 0.5,
    br: int = 400000,
) -> np.ndarray:
    m.eval()
    g = torch.Generator().manual_seed(sd)
    c = logit(th)
    t = torch.from_numpy(np.asarray(y).astype(bool))
    v = torch.from_numpy(x)
    o = np.zeros(len(x), dtype=np.float64)
    b = max(1, br // n)
    for i in range(0, len(x), b):
        q = v[i : i + b].repeat_interleave(n, dim=0)
        z = m(q + sg * torch.randn(q.shape, generator=g))
        k = (z >= c) == t[i : i + b].repeat_interleave(n)
        o[i : i + b] = k.reshape(-1, n).double().mean(dim=1).numpy()
    return o


def sample_rows_per_class(ix: np.ndarray, y: np.ndarray, n: int, sd: int) -> np.ndarray:
    r = np.random.default_rng(sd)
    o = []
    for c in (0, 1):
        w = ix[y[ix] == c]
        o.append(w if len(w) <= n else r.choice(w, size=n, replace=False))
    return np.concatenate(o)


def tune_label_only_sigma(
    rs: ReferenceModelSet, df: pd.DataFrame, lc: dict[str, Any], sd: int, th: float
) -> tuple[float, dict[str, float]]:
    y = df["Class"].to_numpy()
    n = int(lc["tuning_rows_per_class"])
    au: dict[str, float] = {}
    for sg in lc["sigmas"]:
        a = []
        for i in range(int(lc["tuning_models"])):
            s = rs.splits[i]
            ix = [sample_rows_per_class(s[k], y, n, sd + i) for k in ("members", "nonmembers")]
            w = np.concatenate(ix)
            im = np.repeat([True, False], [len(ix[0]), len(ix[1])])
            sc = build_feature_scaler(df.iloc[s["members"]])
            v = compute_label_only_scores(
                rs.models[i],
                sc.transform_features(df.iloc[w]),
                y[w],
                float(sg),
                int(lc["tuning_perturbations"]),
                sd + i,
                th,
                int(lc["batch_rows"]),
            )
            a += [roc_auc_score(im[y[w] == c], v[y[w] == c]) for c in (0, 1)]
        au[f"{sg:g}"] = float(np.mean(a))
    b = max(au, key=au.get)
    return float(b), au


def run_output_mode_job(
    gc: dict[str, Any], oc: dict[str, Any], s: int, n: str
) -> list[dict[str, Any]]:
    df = load_raw_dataset(gc["data_path"])
    sp = build_target_splits(gc, df, s)
    t = {q["target"]: q for q in expand_grid_targets(gc)}[n]
    _, el, _ = make_torch_dataloaders(df, sp, bs=t["batch_size"], seed=s)
    mb, nm = el["members"].dataset.tensors, el["nonmembers"].dataset.tensors
    m = load_target_model(t["recipe"], build_target_model_path(t, s))
    rs = load_cached_reference_models(gc, t, df, sp, s)
    im, y = stack_member_nonmember_labels(mb, nm)
    d, th = int(oc["rounding_decimals"]), float(oc["decision_threshold"])
    g = collect_rmia_signals(m, mb, nm, df, sp, rs)
    h = round_rmia_signals(g, d)
    q = gc["attack_settings"]["rmia"]
    a, gm = float(q["offline_a"]), float(q["gamma"])
    ix = np.concatenate([sp["members"], sp["nonmembers"]])
    zr = compute_reference_true_label_logits(rs, df, ix)
    vm = gc["attack_settings"]["lira"]["variance"]
    x = np.concatenate([mb[0].numpy(), nm[0].numpy()])
    with torch.no_grad():
        zt = m(torch.from_numpy(x)).double().numpy()
    lc = oc["label_only"]
    sg, au = tune_label_only_sigma(rs, df, lc, 100 * s, th)
    v = {
        ("full", "rmia"): compute_offline_rmia_scores(g, a, gm),
        ("full", "lira"): compute_offline_lira_scores(np.where(y == 1, zt, -zt), zr, vm),
        ("rounded", "rmia"): compute_offline_rmia_scores(h, a, gm),
        ("rounded", "lira"): compute_offline_lira_scores(
            convert_rounded_probability_to_logit(h.target_x, d),
            convert_rounded_probability_to_logit(h.reference_x, d),
            vm,
        ),
        ("label_only", "label_only"): compute_label_only_scores(
            m, x, y, sg, int(lc["perturbations"]), 100 * s + 50, th, int(lc["batch_rows"])
        ),
    }
    save_arrays_atomically(
        oc["scores_dir"] / f"{n}_seed{s}.npz",
        rows=ix,
        is_member=im,
        y=y,
        **{f"{i}__{j}": k for (i, j), k in v.items()},
    )
    pf = torch.sigmoid(torch.from_numpy(zt)).numpy()
    fl = float(((round_probabilities(pf, d) >= th) != (pf >= th)).mean())
    me = float(gc["attack_settings"]["min_expected_false_positives"])
    rows = [
        {
            "seed": s,
            "target": n,
            "output": i,
            "attack": j,
            "sigma": sg if i == "label_only" else np.nan,
            "sigma_reference_auc": au[f"{sg:g}"] if i == "label_only" else np.nan,
            "decisions_changed_if_client_thresholds_rounded": fl if i == "rounded" else 0.0,
            **evaluate_attack(k, im, y, me),
        }
        for (i, j), k in v.items()
    ]
    log_structured_event(lg, "output_mode_job_finished", seed=s, target=n, sigma=sg, sigma_auc=au)
    return rows


def run_output_mode_grid(gc: dict[str, Any], oc: dict[str, Any]) -> pd.DataFrame:
    d = read_grid_rows(oc["rows_csv"])
    dn = set(zip(d["seed"], d["target"], strict=True)) if len(d) else set()
    js = [(s, n) for n in oc["targets"] for s in oc["seeds"] if (s, n) not in dn]
    if js:
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[k] = "1"
        with ProcessPoolExecutor(
            max_workers=min(int(oc["workers"]), len(js)), initializer=limit_worker_to_one_thread
        ) as ex:
            for f in as_completed([ex.submit(run_output_mode_job, gc, oc, s, n) for s, n in js]):
                append_grid_rows_atomically(oc["rows_csv"], f.result())
    return read_grid_rows(oc["rows_csv"])


def summarise_output_modes(d: pd.DataFrame) -> pd.DataFrame:
    g = d.sort_values("seed").groupby(["target", "output", "attack"], sort=False)
    o = pd.DataFrame({"n_seeds": g["seed"].count()})
    for b in SUBSETS:
        for k in METRICS:
            c = f"{b}_{k}"
            o[f"{c}_mean"], o[f"{c}_std"] = g[c].mean(), g[c].std()
    o["sigma_median"] = g["sigma"].median()
    k = "decisions_changed_if_client_thresholds_rounded"
    o[f"{k}_mean"] = g[k].mean()
    o = o.reset_index()
    r = {v: i for ks in (TARGET_ORDER, OUTPUT_ORDER, ("rmia", "lira")) for i, v in enumerate(ks)}
    k = pd.DataFrame({c: o[c].map(r).fillna(9) for c in ("target", "output", "attack")})
    return o.loc[k.sort_values(["target", "output", "attack"]).index].reset_index(drop=True)

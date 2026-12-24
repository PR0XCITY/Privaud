import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import binom
from sklearn.metrics import roc_auc_score

from privaud.attacks.rmia import run_rmia_attack
from privaud.attacks.scores import AttackOutput
from privaud.data import build_tensor_dataset, load_raw_dataset, make_torch_dataloaders
from privaud.dp import train_dp_mlp
from privaud.experiments import (
    append_grid_rows_atomically,
    build_dp_target_name,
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

lg = get_structured_logger("privaud.audit")

GROUPS = ("all", "fraud")
MAX_LOWER_BOUND = 50.0


class PrivacyViolationError(RuntimeError):
    pass


@dataclass(frozen=True)
class CanarySplit:
    canaries: np.ndarray
    included: np.ndarray
    splits: dict[str, np.ndarray]


def load_audit_config(p: Path, root: Path, quick: bool = False) -> dict[str, Any]:
    cf = load_yaml_config(p)
    q = cf.pop("quick", {})
    if quick:
        cf.update(q)
    for k in ("rows_csv", "scores_dir", "model_dir", "summary_dir"):
        cf[k] = root / cf[k]
    cf["retest"]["rows_csv"] = root / cf["retest"]["rows_csv"]
    return cf


def build_canary_split(
    sp: dict[str, np.ndarray], y: np.ndarray, m: int, p: float, sd: int
) -> CanarySplit:
    r = np.random.default_rng(sd)
    po = np.concatenate([sp["members"], sp["nonmembers"]])
    fr = r.permutation(po[y[po] == 1])[:m]
    no = r.choice(po[y[po] == 0], size=m - len(fr), replace=False)
    c = np.sort(np.concatenate([fr, no]))
    b = r.random(len(c)) < p
    tr = np.sort(np.concatenate([np.setdiff1d(sp["members"], c), c[b]]))
    s = {**sp, "members": tr, "nonmembers": np.setdiff1d(sp["nonmembers"], c)}
    return CanarySplit(canaries=c, included=b, splits=s)


def count_correct_guesses(s: np.ndarray, b: np.ndarray, kp: int, km: int) -> int:
    o = np.argsort(-s, kind="stable")
    return int(b[o[:kp]].sum() + (~b[o[len(o) - km :]]).sum())


def compute_epsilon_lower_bound(c: int, r: int, be: float = 0.05) -> float:
    if not 0 <= c <= r:
        raise ValueError(f"correct guesses {c} must be between 0 and {r}")

    def compute_tail_gap(e: float) -> float:
        return float(binom.sf(c - 1, r, expit(e))) - be

    if r == 0 or compute_tail_gap(0.0) >= 0:
        return 0.0
    if compute_tail_gap(MAX_LOWER_BOUND) < 0:
        return MAX_LOWER_BOUND
    return float(brentq(compute_tail_gap, 0.0, MAX_LOWER_BOUND, xtol=1e-6))


def audit_canary_scores(
    s: np.ndarray, b: np.ndarray, kp: list[int], km: list[int], be: float, sd: int
) -> dict[str, Any]:
    q = np.random.default_rng(sd).permutation(len(s))
    s, b = np.asarray(s, dtype=np.float64)[q], np.asarray(b, dtype=bool)[q]
    o = {"epsilon_lower_bound": 0.0, "k_plus": 0, "k_minus": 0, "correct": 0, "guesses": 0}
    n = 0
    for i in kp:
        for j in km:
            if i + j == 0 or i + j > len(s):
                continue
            n += 1
            c = count_correct_guesses(s, b, i, j)
            e = compute_epsilon_lower_bound(c, i + j, be)
            if e > o["epsilon_lower_bound"] or o["guesses"] == 0:
                o = {
                    "epsilon_lower_bound": e,
                    "k_plus": i,
                    "k_minus": j,
                    "correct": c,
                    "guesses": i + j,
                }
    return {**o, "settings_tried": n}


def audit_with_correction(
    s: np.ndarray, b: np.ndarray, ac: dict[str, Any], sd: int
) -> dict[str, Any]:
    kp, km, be = list(ac["k_plus"]), list(ac["k_minus"]), float(ac["significance"])
    o = audit_canary_scores(s, b, kp, km, be, sd)
    c = audit_canary_scores(s, b, kp, km, be / o["settings_tried"], sd)
    return {**o, "epsilon_lower_bound_corrected": c["epsilon_lower_bound"]}


def check_bounds_respect_promise(d: pd.DataFrame) -> None:
    f = np.isfinite(d["epsilon"])
    ks = ["epsilon", "seed", "group", "epsilon_lower_bound"]
    u = d[f & (d["epsilon_lower_bound"] > d["epsilon"])]
    if len(u):
        log_structured_event(
            lg,
            "uncorrected_bound_exceeds_promise",
            logging.ERROR,
            rows=u[ks].to_dict("records"),
        )
    v = d[f & (d["epsilon_lower_bound_corrected"] > d["epsilon"])]
    if len(v):
        k = v[ks].to_dict("records")
        raise PrivacyViolationError(f"measured lower bound exceeds the promised epsilon: {k}")


def train_and_score_canaries(
    gc: dict[str, Any], ac: dict[str, Any], s: int, e: float, dw: int = 0
) -> tuple[AttackOutput, np.ndarray, float]:
    df = load_raw_dataset(gc["data_path"])
    y = df["Class"].to_numpy()
    sp = build_target_splits(gc, df, s)
    t = {q["target"]: q for q in expand_grid_targets(gc)}[build_dp_target_name(e)]
    sd = int(ac["canary_seed_offset"]) + s + 1000 * dw
    cs = build_canary_split(sp, y, int(ac["canaries"]), float(ac["include_probability"]), sd)
    ts = s + 1000 * dw
    tl, el, sc = make_torch_dataloaders(df, cs.splits, bs=t["batch_size"], seed=ts)
    rc = {**t["recipe"], "output_dir": None if dw else str(ac["model_dir"])}
    o = train_dp_mlp(rc, (tl, el), ts, e)
    rs = load_cached_reference_models(gc, t, df, sp, s)
    a, b = cs.canaries[cs.included], cs.canaries[~cs.included]
    q = gc["attack_settings"]["rmia"]
    r = run_rmia_attack(
        o.model,
        build_tensor_dataset(df.iloc[a], sc).tensors,
        build_tensor_dataset(df.iloc[b], sc).tensors,
        df,
        {"members": a, "nonmembers": b},
        rs,
        float(q["offline_a"]),
        float(q["gamma"]),
        cs.splits["members"],
    )
    return r, np.append(a, b), float(o.epsilon_spent)


def count_shuffled_guesses(s: np.ndarray, b: np.ndarray, kp: int, km: int, sd: int) -> int:
    q = np.random.default_rng(sd).permutation(len(s))
    return count_correct_guesses(s[q], b[q], kp, km)


def run_retest_job(gc: dict[str, Any], ac: dict[str, Any], s: int, dw: int) -> list[dict[str, Any]]:
    e = float(ac["retest"]["epsilon"])
    r, _, es = train_and_score_canaries(gc, ac, s, e, dw)
    rows = []
    for g in GROUPS:
        w = np.ones(len(r.y), dtype=bool) if g == "all" else r.y == 1
        for kp, km in ac["retest"]["settings"]:
            c = count_shuffled_guesses(r.scores[w], r.is_member[w], kp, km, s + 1000 * dw)
            rows.append(
                {
                    "epsilon": e,
                    "epsilon_spent": es,
                    "seed": s,
                    "draw": dw,
                    "group": g,
                    "k_plus": kp,
                    "k_minus": km,
                    "correct": c,
                    "guesses": kp + km,
                }
            )
    return rows


def run_audit_retest(gc: dict[str, Any], ac: dict[str, Any]) -> pd.DataFrame:
    rt = ac["retest"]
    d = read_grid_rows(rt["rows_csv"])
    dn = set(zip(d["seed"], d["draw"], strict=True)) if len(d) else set()
    js = [(s, w) for w in range(1, int(rt["draws"]) + 1) for s in ac["seeds"] if (s, w) not in dn]
    if js:
        with ProcessPoolExecutor(
            max_workers=int(ac["workers"]), initializer=limit_worker_to_one_thread
        ) as ex:
            for f in as_completed([ex.submit(run_retest_job, gc, ac, s, w) for s, w in js]):
                append_grid_rows_atomically(rt["rows_csv"], f.result())
    return read_grid_rows(rt["rows_csv"])


def summarise_audit_retest(d: pd.DataFrame, be: float) -> pd.DataFrame:
    g = d.groupby(["epsilon", "group", "k_plus", "k_minus"], sort=False)
    o = g[["correct", "guesses"]].sum()
    o["runs"] = g["correct"].count()
    n = len(o)
    v = o[["correct", "guesses"]].to_numpy()
    o["pooled_lower_bound"] = [compute_epsilon_lower_bound(int(c), int(r), be) for c, r in v]
    o["pooled_lower_bound_corrected"] = [
        compute_epsilon_lower_bound(int(c), int(r), be / n) for c, r in v
    ]
    return o.reset_index()


def run_audit_job(gc: dict[str, Any], ac: dict[str, Any], s: int, e: float) -> list[dict[str, Any]]:
    r, ix, es = train_and_score_canaries(gc, ac, s, e)
    sd = int(ac["canary_seed_offset"]) + s
    n = f"{build_dp_target_name(e)}_seed{s}.npz"
    save_arrays_atomically(
        ac["scores_dir"] / n, scores=r.scores, included=r.is_member, y=r.y, rows=ix
    )
    rows = []
    for g in GROUPS:
        w = np.ones(len(r.y), dtype=bool) if g == "all" else r.y == 1
        rows.append(
            {
                "epsilon": e,
                "epsilon_spent": es,
                "seed": s,
                "group": g,
                "canaries": int(w.sum()),
                "included": int(r.is_member[w].sum()),
                "attack_auc": float(roc_auc_score(r.is_member[w], r.scores[w])),
                **audit_with_correction(r.scores[w], r.is_member[w], ac, sd),
            }
        )
    log_structured_event(lg, "audit_job_finished", seed=s, epsilon=e, rows=rows)
    return rows


def run_privacy_audit(gc: dict[str, Any], ac: dict[str, Any]) -> pd.DataFrame:
    d = read_grid_rows(ac["rows_csv"])
    dn = set(zip(d["seed"], d["epsilon"], strict=True)) if len(d) else set()
    js = [(s, float(e)) for e in ac["epsilons"] for s in ac["seeds"] if (s, float(e)) not in dn]
    if js:
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[k] = "1"
        with ProcessPoolExecutor(
            max_workers=min(int(ac["workers"]), len(js)), initializer=limit_worker_to_one_thread
        ) as ex:
            for f in as_completed([ex.submit(run_audit_job, gc, ac, s, e) for s, e in js]):
                append_grid_rows_atomically(ac["rows_csv"], f.result())
    return read_grid_rows(ac["rows_csv"])


def summarise_privacy_audit(d: pd.DataFrame) -> pd.DataFrame:
    g = d.sort_values("epsilon", ascending=False).groupby(["epsilon", "group"], sort=False)
    o = g["epsilon_lower_bound"].agg(["mean", "std", "max", "count"])
    o.columns = ["lower_bound_mean", "lower_bound_std", "lower_bound_max", "n_seeds"]
    o["lower_bound_corrected_max"] = g["epsilon_lower_bound_corrected"].max()
    o["attack_auc_mean"], o["attack_auc_std"] = g["attack_auc"].mean(), g["attack_auc"].std()
    o["canaries_mean"] = g["canaries"].mean()
    o["epsilon_spent_max"] = g["epsilon_spent"].max()
    o["settings_tried"] = g["settings_tried"].max()
    return o.reset_index()

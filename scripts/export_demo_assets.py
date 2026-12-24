import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from privaud.attacks.rmia import run_rmia_attack
from privaud.attacks.shadow import build_shared_reference_config, train_or_load_reference_models
from privaud.data import (
    build_membership_splits,
    load_raw_dataset,
    make_torch_dataloaders,
    verify_dataset_checksum,
)
from privaud.dp import format_epsilon_label
from privaud.experiments import (
    UTILITY_KEYS,
    build_dp_target_name,
    expand_grid_targets,
    load_grid_config,
    load_grid_results,
    order_grid_targets,
    summarise_grid_metric,
)
from privaud.findings import adjust_p_values_with_holm, run_paired_class_test
from privaud.logs import get_structured_logger, log_structured_event
from privaud.models import load_fraud_mlp_safetensors

ROOT = Path(__file__).resolve().parents[1]
EPSILONS = (math.inf, 5.0, 1.0, 0.5)
SEED = 0
RECORDS_PER_GROUP = 50
MAX_ASSET_BYTES = 20 * 1024 * 1024
FIGURES = ("fig_privacy_utility", "fig_per_class_leakage", "fig_per_class_auc")
SUMMARY_KEYS = (
    *(f"utility_{k}" for k in UTILITY_KEYS),
    "overall_auc",
    "overall_tpr_at_0.1pct_fpr",
    "fraud_auc",
    "normal_auc",
    "fraud_tpr_at_1pct_fpr",
    "normal_tpr_at_1pct_fpr",
)

lg = get_structured_logger("privaud.demo.export")


def sample_stratified_records(m: np.ndarray, y: np.ndarray, n: int, s: int) -> np.ndarray:
    r = np.random.default_rng(s)
    ix = [
        r.choice(np.flatnonzero((m == a) & (y == c)), size=n, replace=False)
        for a in (True, False)
        for c in (0, 1)
    ]
    return r.permutation(np.concatenate(ix))


def convert_nan_to_none(v: float) -> float | None:
    return None if math.isnan(v) else v


def build_demo_summary(g: pd.DataFrame) -> dict[str, Any]:
    o: dict[str, Any] = {"seeds": int(g["seed"].nunique()), "attack": "rmia", "targets": {}}
    for t in order_grid_targets(g):
        d = {}
        for k in SUMMARY_KEYS:
            m, s = summarise_grid_metric(g, t, "rmia", k)
            d[k] = {"mean": convert_nan_to_none(m), "std": convert_nan_to_none(s)}
        o["targets"][t] = d
    o["class_tests"] = {}
    for k in ("auc", "tpr_at_1pct_fpr"):
        ts = order_grid_targets(g)
        rs = [run_paired_class_test(g, t, "rmia", k) for t in ts]
        hs = adjust_p_values_with_holm([r["p"] for r in rs])
        o["class_tests"][k] = {
            r["target"]: {
                "fraud": r["fraud"],
                "normal": r["normal"],
                "p_holm": convert_nan_to_none(h),
            }
            for r, h in zip(rs, hs, strict=True)
        }
    return o


def export_demo_assets(cf: dict[str, Any], od: Path) -> None:
    verify_dataset_checksum(cf["data_path"], cf["data_config"])
    g = load_grid_results(cf["grid_csv"])
    df = load_raw_dataset(cf["data_path"])
    sc = cf["splits"]
    sp = build_membership_splits(
        df,
        SEED,
        tf=sc["target_fraction"],
        mf=sc["member_fraction"],
        vf=sc["validation_fraction"],
        od=None,
    )
    ts = {t["target"]: t for t in expand_grid_targets(cf)}
    ac = cf["attack_settings"]
    (od / "models").mkdir(parents=True, exist_ok=True)
    ix, ds, ss = None, {}, []
    for e in EPSILONS:
        t = ts[build_dp_target_name(e)]
        lb = format_epsilon_label(e)
        _, el, _ = make_torch_dataloaders(df, sp, bs=t["batch_size"], seed=SEED)
        mb, nm = el["members"].dataset.tensors, el["nonmembers"].dataset.tensors
        p = Path(t["output_dir"]) / t["recipe"]["name"] / f"seed_{SEED}.safetensors"
        rs = train_or_load_reference_models(
            t["recipe"],
            build_shared_reference_config(ac, t["batch_size"]),
            df,
            sp,
            SEED,
            cf["reference_dir"],
            t["epsilon"],
        )
        if rs.trained:
            raise RuntimeError(f"epsilon {lb} had uncached reference models; rerun the full grid")
        m = load_fraud_mlp_safetensors(t["recipe"], p)
        q = ac["rmia"]
        o = run_rmia_attack(m, mb, nm, df, sp, rs, float(q["offline_a"]), float(q["gamma"]))
        check_scores_match_grid(g, t["target"], o.scores, o.is_member)
        if ix is None:
            ix = sample_stratified_records(o.is_member, o.y, RECORDS_PER_GROUP, SEED)
            x = np.concatenate([mb[0].numpy(), nm[0].numpy()])[ix]
            ds = {"features": x, "is_fraud": o.y[ix].astype(bool), "is_member": o.is_member[ix]}
        ss.append(o.scores[ix].astype(np.float64))
        shutil.copyfile(p, od / "models" / f"eps_{lb}.safetensors")
    np.savez_compressed(od / "records.npz", **ds, rmia_scores=np.stack(ss))
    r = ts[build_dp_target_name(EPSILONS[0])]["recipe"]
    j = {
        "epsilons": [format_epsilon_label(e) for e in EPSILONS],
        "model": {"hidden": r["hidden"], "dropout": r["dropout"]},
        "seed": SEED,
        **build_demo_summary(g),
    }
    (od / "summary.json").write_text(
        json.dumps(j, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    for n in FIGURES:
        shutil.copyfile(cf["figures_dir"] / f"{n}.png", od / f"{n}.png")
    b = sum(p.stat().st_size for p in od.rglob("*") if p.is_file())
    if b > MAX_ASSET_BYTES:
        raise RuntimeError(f"demo assets are {b} bytes, limit is {MAX_ASSET_BYTES}")
    log_structured_event(lg, "demo_assets_written", output_dir=str(od), total_bytes=b)


def check_scores_match_grid(g: pd.DataFrame, t: str, s: np.ndarray, m: np.ndarray) -> None:
    w = (g["target"] == t) & (g["attack"] == "rmia") & (g["seed"] == SEED)
    a, b = float(g.loc[w, "overall_auc"].iloc[0]), float(roc_auc_score(m, s))
    if not math.isclose(a, b, abs_tol=1e-9):
        raise RuntimeError(f"{t}: exported scores give AUC {b}, grid has {a}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "grid.yaml")
    a = ap.parse_args()
    export_demo_assets(load_grid_config(a.config, ROOT), ROOT / "app" / "assets")


if __name__ == "__main__":
    main()

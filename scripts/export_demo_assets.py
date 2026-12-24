import argparse
import json
import math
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
    build_dp_target_name,
    expand_grid_targets,
    load_grid_config,
    load_grid_results,
)
from privaud.logs import get_structured_logger, log_structured_event
from privaud.models import load_fraud_mlp_safetensors
from privaud.onnx_export import export_fraud_mlp_to_onnx

ROOT = Path(__file__).resolve().parents[1]
EPSILONS = (math.inf, 5.0, 1.0, 0.5)
SEED = 0
RECORDS_PER_GROUP = 50
MAX_ASSET_BYTES = 10 * 1024 * 1024
SUMMARY_COLUMNS = {
    "auprc": "utility_auprc",
    "fraud_recall_at_1pct_fpr": "utility_fraud_recall_at_1pct_fpr",
    "tpr_at_0.1pct_fpr": "overall_tpr_at_0.1pct_fpr",
    "fraud_auc": "fraud_auc",
    "normal_auc": "normal_auc",
    "fraud_tpr_at_1pct_fpr": "fraud_tpr_at_1pct_fpr",
    "normal_tpr_at_1pct_fpr": "normal_tpr_at_1pct_fpr",
}

lg = get_structured_logger("privaud.demo.export")


def sample_stratified_records(m: np.ndarray, y: np.ndarray, n: int, s: int) -> np.ndarray:
    r = np.random.default_rng(s)
    ix = [
        r.choice(np.flatnonzero((m == a) & (y == c)), size=n, replace=False)
        for a in (True, False)
        for c in (0, 1)
    ]
    return r.permutation(np.concatenate(ix))


def build_demo_summary(p: Path) -> dict[str, Any]:
    d = pd.read_csv(p)
    d = d[(d["attack"] == "rmia") & d["epsilon"].notna()].sort_values("epsilon", ascending=False)
    rs = []
    for _, r in d.iterrows():
        o: dict[str, Any] = {"epsilon": format_epsilon_label(float(r["epsilon"]))}
        for k, c in SUMMARY_COLUMNS.items():
            o[k] = {"mean": round(float(r[f"{c}_mean"]), 6), "std": round(float(r[f"{c}_std"]), 6)}
        o["class_auc_p"] = round(float(r["class_auc_p_holm"]), 6)
        o["class_tpr_p"] = round(float(r["class_tpr_at_1pct_fpr_p_holm"]), 6)
        rs.append(o)
    return {"attack": "rmia", "seeds": int(d["n_seeds"].iloc[0]), "epsilons": rs}


def build_demo_records(
    x: np.ndarray, y: np.ndarray, m: np.ndarray, ss: dict[str, np.ndarray]
) -> dict[str, Any]:
    return {
        "seed": SEED,
        "records": [
            {
                "id": i + 1,
                "fraud": bool(y[i]),
                "member": bool(m[i]),
                "features": [round(float(v), 6) for v in x[i]],
                "attack": {e: round(float(s[i]), 6) for e, s in ss.items()},
            }
            for i in range(len(y))
        ],
    }


def write_compact_json(p: Path, o: dict[str, Any]) -> None:
    p.write_text(json.dumps(o, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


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
    ix, ds, ss = None, (), {}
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
            ds = (x, o.y[ix], o.is_member[ix])
        ss[lb] = o.scores[ix]
        export_fraud_mlp_to_onnx(m, od / "models" / f"eps_{lb}.onnx")
    write_compact_json(od / "records.json", build_demo_records(*ds, ss))
    write_compact_json(
        od / "summary.json", build_demo_summary(cf["findings_path"].parent / "grid_summary.csv")
    )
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
    export_demo_assets(load_grid_config(a.config, ROOT), ROOT / "web" / "public" / "assets")


if __name__ == "__main__":
    main()

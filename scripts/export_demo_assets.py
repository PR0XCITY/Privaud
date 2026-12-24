import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from opacus.accountants.utils import get_noise_multiplier
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from privaud.attacks.rmia import RmiaSignals, compute_offline_rmia_scores, run_rmia_attack
from privaud.attacks.scores import compute_true_label_logit
from privaud.data import (
    build_feature_scaler,
    load_raw_dataset,
    make_torch_dataloaders,
    verify_dataset_checksum,
)
from privaud.dp import format_epsilon_label
from privaud.experiments import (
    build_dp_target_name,
    build_target_model_path,
    expand_grid_targets,
    load_grid_config,
    load_grid_results,
)
from privaud.logs import get_structured_logger, log_structured_event
from privaud.models import load_fraud_mlp_safetensors
from privaud.onnx_export import RescaledModel, export_fraud_mlp_to_onnx
from privaud.output_modes import load_output_modes_config
from privaud.vulnerability import (
    build_target_splits,
    load_cached_reference_models,
    load_vulnerability_config,
)
from privaud.xgb_model import load_target_model

ROOT = Path(__file__).resolve().parents[1]
EPSILONS = (math.inf, 10.0, 1.0)
FAMILIES = ("mlp_plain", "xgb_target", "xgb_deep")
SEED = 0
RECORDS_PER_GROUP = 50
EXPOSED_FRAUD_PER_GROUP = 15
LIVE_REFERENCES = 4
LIVE_POPULATION = 300
MAX_ASSET_BYTES = 15 * 1024 * 1024
OUTPUT_FILES = {
    "full": "full__rmia",
    "rounded": "rounded__rmia",
    "label_only": "label_only__label_only",
}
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


def round_estimate(r: pd.Series, k: str) -> dict[str, float]:
    return {"mean": round(float(r[f"{k}_mean"]), 6), "std": round(float(r[f"{k}_std"]), 6)}


def sample_demo_records(
    m: np.ndarray, y: np.ndarray, v: np.ndarray, n: int, ne: int, s: int
) -> np.ndarray:
    r = np.random.default_rng(s)
    ix = []
    for a in (True, False):
        for c in (0, 1):
            w = np.flatnonzero((m == a) & (y == c))
            q = np.where(np.isfinite(v[w]), v[w], -np.inf)
            t = w[np.argsort(-q, kind="stable")[: ne if c else 0]]
            ix.append(np.append(t, r.choice(np.setdiff1d(w, t), size=n - len(t), replace=False)))
    return r.permutation(np.concatenate(ix))


def build_level_summary(p: Path) -> list[dict[str, Any]]:
    d = pd.read_csv(p)
    d = d[(d["attack"] == "rmia") & d["epsilon"].notna()].sort_values("epsilon", ascending=False)
    rs = []
    for _, r in d.iterrows():
        o: dict[str, Any] = {"epsilon": format_epsilon_label(float(r["epsilon"]))}
        o |= {k: round_estimate(r, c) for k, c in SUMMARY_COLUMNS.items()}
        o["class_auc_p"] = round(float(r["class_auc_p_holm"]), 6)
        o["class_tpr_p"] = round(float(r["class_tpr_at_1pct_fpr_p_holm"]), 6)
        rs.append(o)
    return rs


def build_family_summary(p: Path) -> list[dict[str, Any]]:
    d = pd.read_csv(p)
    d = d[d["attack"] == "rmia"].set_index("target")
    ks = ("auprc", "fraud_auc", "normal_auc", "fraud_tpr_at_1pct_fpr")
    return [
        {"family": n, **{k: round_estimate(d.loc[n], SUMMARY_COLUMNS[k]) for k in ks}}
        for n in FAMILIES
    ]


def build_audit_summary(p: Path) -> dict[str, Any]:
    d = pd.read_csv(p)
    d = d[d["group"] == "all"]
    return {
        "canaries": int(d["canaries"].max()),
        "settings": int(d["settings_tried"].max()),
        "epsilons": [
            {
                "epsilon": format_epsilon_label(float(e)),
                "bound": round(float(g["epsilon_lower_bound"].mean()), 4),
                "corrected": round(float(g["epsilon_lower_bound_corrected"].mean()), 4),
            }
            for e, g in sorted(d.groupby("epsilon"), reverse=True)
        ],
    }


def build_worst_summary(p: Path) -> list[dict[str, Any]]:
    d = pd.read_csv(p)
    d = d[(d["attack"] == "rmia") & (d["group"] == "most_vulnerable_fraud")]
    return [
        {
            "epsilon": n.removeprefix("dp_eps_"),
            "records": int(r["records"]),
            "auc": round_estimate(r, "auc"),
        }
        for n, r in d.set_index("target").iterrows()
        if n in {build_dp_target_name(e) for e in EPSILONS}
    ]


def build_output_summary(p: Path) -> list[dict[str, Any]]:
    d = pd.read_csv(p)
    d = d[d["attack"].isin(["rmia", "label_only"]) & d["target"].isin(FAMILIES)]
    return [
        {
            "family": r["target"],
            "output": r["output"],
            "auc": round_estimate(r, "fraud_auc"),
            "tpr": round_estimate(r, "fraud_tpr_at_1pct_fpr"),
        }
        for _, r in d.iterrows()
    ]


def write_compact_json(p: Path, o: dict[str, Any]) -> None:
    p.write_text(json.dumps(o, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def check_scores_match_grid(g: pd.DataFrame, t: str, s: np.ndarray, m: np.ndarray) -> None:
    w = (g["target"] == t) & (g["attack"] == "rmia") & (g["seed"] == SEED)
    a, b = float(g.loc[w, "overall_auc"].iloc[0]), float(roc_auc_score(m, s))
    if not math.isclose(a, b, abs_tol=1e-9):
        raise RuntimeError(f"{t}: exported scores give AUC {b}, grid has {a}")


def compute_live_scores(
    ms: list[Any],
    x: np.ndarray,
    y: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    q: dict[str, Any],
) -> np.ndarray:
    a, b = [
        np.stack(
            [
                expit(compute_true_label_logit(m, torch.from_numpy(v), torch.from_numpy(w)))
                for m in ms
            ]
        )
        for v, w in ((x, y), (px, py))
    ]
    return compute_offline_rmia_scores(
        RmiaSignals(a[0], b[0], a[1:], b[1:]), float(q["offline_a"]), float(q["gamma"])
    )


def load_family_scores(
    od: Path, ts: dict[str, Any], ix: np.ndarray, x: np.ndarray
) -> list[dict[str, Any]]:
    o: list[dict[str, Any]] = [{} for _ in ix]
    for n in FAMILIES:
        with np.load(od / f"{n}_seed{SEED}.npz", allow_pickle=False) as z:
            v = {k: z[f] for k, f in OUTPUT_FILES.items()}
        m = load_target_model(ts[n]["recipe"], build_target_model_path(ts[n], SEED))
        with torch.no_grad():
            p = torch.sigmoid(m(torch.from_numpy(x)).double()).numpy()
        for i, j in enumerate(ix):
            o[i][n] = {"score": round(float(p[i]), 6)}
            o[i][n] |= {k: round(float(s[j]), 6) for k, s in v.items()}
    return o


def export_demo_assets(gc: dict[str, Any], od: Path) -> None:
    verify_dataset_checksum(gc["data_path"], gc["data_config"])
    vc = load_vulnerability_config(ROOT / "configs" / "vulnerability.yaml", ROOT)
    oc = load_output_modes_config(ROOT / "configs" / "output_modes.yaml", ROOT)
    g = load_grid_results(gc["grid_csv"])
    df = load_raw_dataset(gc["data_path"])
    sp = build_target_splits(gc, df, SEED)
    ts = {t["target"]: t for t in expand_grid_targets(gc)}
    rows = np.concatenate([sp["members"], sp["nonmembers"]])
    with np.load(vc["scores_dir"] / "records.npz", allow_pickle=False) as z:
        vu = z["vulnerability"][rows]
    y = df["Class"].to_numpy()[rows]
    im = np.arange(len(rows)) < len(sp["members"])
    ix = sample_demo_records(im, y, vu, RECORDS_PER_GROUP, EXPOSED_FRAUD_PER_GROUP, SEED)
    sc = build_feature_scaler(df.iloc[sp["members"]])
    x = sc.transform_features(df.iloc[rows[ix]])
    q = gc["attack_settings"]["rmia"]
    md = od / "models"
    md.mkdir(parents=True, exist_ok=True)
    for p in md.glob("*.onnx"):
        p.unlink()
    lv, po, ns = {}, None, {}
    for e in EPSILONS:
        t, lb = ts[build_dp_target_name(e)], format_epsilon_label(e)
        tl, el, _ = make_torch_dataloaders(df, sp, bs=t["batch_size"], seed=SEED)
        rs = load_cached_reference_models(gc, t, df, sp, SEED)
        if rs.trained:
            raise RuntimeError(f"epsilon {lb} had uncached reference models; rerun the full grid")
        m = load_fraud_mlp_safetensors(t["recipe"], build_target_model_path(t, SEED))
        mb, nm = el["members"].dataset.tensors, el["nonmembers"].dataset.tensors
        f = run_rmia_attack(m, mb, nm, df, sp, rs, float(q["offline_a"]), float(q["gamma"]))
        check_scores_match_grid(g, t["target"], f.scores, f.is_member)
        if po is None:
            po = np.random.default_rng(SEED).choice(
                rs.population, size=LIVE_POPULATION, replace=False
            )
        rf = [
            RescaledModel(a, sc, build_feature_scaler(df.iloc[b["members"]])).eval()
            for a, b in zip(rs.models[:LIVE_REFERENCES], rs.splits, strict=False)
        ]
        px, py = sc.transform_features(df.iloc[po]), df["Class"].to_numpy(copy=True)[po]
        lv[lb] = compute_live_scores([m, *rf], x, y[ix], px, py, q)
        export_fraud_mlp_to_onnx(m, md / f"eps_{lb}_target.onnx")
        for i, r in enumerate(rf):
            export_fraud_mlp_to_onnx(r, md / f"eps_{lb}_ref{i + 1}.onnx")
        if math.isfinite(e):
            ns[lb] = round(
                get_noise_multiplier(
                    target_epsilon=e,
                    target_delta=float(gc["dp"]["delta"]),
                    sample_rate=1 / len(tl),
                    epochs=int(gc["dp"]["epochs"]),
                ),
                4,
            )
    fa = load_family_scores(oc["scores_dir"], ts, ix, x)
    write_compact_json(
        od / "records.json",
        {
            "seed": SEED,
            "records": [
                {
                    "id": i + 1,
                    "fraud": bool(y[j]),
                    "member": bool(im[j]),
                    "vulnerability": round(float(vu[j]), 4) if np.isfinite(vu[j]) else None,
                    "features": [round(float(v), 6) for v in x[i]],
                    "attack": {k: round(float(s[i]), 6) for k, s in lv.items()},
                    "families": fa[i],
                }
                for i, j in enumerate(ix)
            ],
        },
    )
    write_compact_json(
        od / "population.json",
        {
            "records": [
                {"fraud": bool(b), "features": [round(float(v), 6) for v in a]}
                for a, b in zip(px, py, strict=True)
            ]
        },
    )
    sd, dp, lo = gc["findings_path"].parent, gc["dp"], oc["label_only"]
    sg = pd.read_csv(sd / "output_modes_per_seed.csv")
    sg = sg[(sg["seed"] == SEED) & (sg["output"] == "label_only")].set_index("target")["sigma"]
    write_compact_json(
        od / "summary.json",
        {
            "attack": "rmia",
            "seeds": len(gc["seeds"]),
            "epsilons": build_level_summary(sd / "grid_summary.csv"),
            "families": build_family_summary(sd / "grid_summary.csv"),
            "audit": build_audit_summary(sd / "audit_per_seed.csv"),
            "worst": build_worst_summary(sd / "worst_case.csv"),
            "outputs": build_output_summary(sd / "output_modes.csv"),
            "settings": {
                "offline_a": float(q["offline_a"]),
                "clip_norm": float(dp["max_grad_norm"]),
                "delta": float(dp["delta"]),
                "epochs": int(dp["epochs"]),
                "batch_size": int(dp["batch_size"]),
                "noise": ns,
                "perturbations": int(lo["perturbations"]),
                "sigma": {n: float(sg[n]) for n in FAMILIES},
                "references": int(gc["num_references"]),
                "population": int(gc["attack_settings"]["references"]["population_size"]),
                "vulnerability_models": len(vc["seeds"]) * (int(gc["num_references"]) + 1),
                "worst_share": float(vc["top_share"]),
                "worst_seeds": len(vc["evaluation_seeds"]),
            },
        },
    )
    b = sum(p.stat().st_size for p in od.rglob("*") if p.is_file())
    if b > MAX_ASSET_BYTES:
        raise RuntimeError(f"demo assets are {b} bytes, limit is {MAX_ASSET_BYTES}")
    log_structured_event(lg, "demo_assets_written", output_dir=str(od), total_bytes=b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "grid.yaml")
    a = ap.parse_args()
    export_demo_assets(load_grid_config(a.config, ROOT), ROOT / "web" / "public" / "assets")


if __name__ == "__main__":
    main()

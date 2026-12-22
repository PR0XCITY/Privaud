import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from privaud.data import (
    build_membership_splits,
    load_data_config,
    load_raw_dataset,
    make_torch_dataloaders,
    verify_dataset_checksum,
)
from privaud.logs import get_structured_logger, log_structured_event
from privaud.metrics import aggregate_over_seeds, compute_utility_metrics
from privaud.train import (
    compute_mean_log_loss,
    compute_mean_unweighted_bce,
    predict_mlp_probabilities,
    predict_xgboost_probabilities,
    train_nonprivate_mlp,
    train_xgboost_reference,
)

ROOT = Path(__file__).resolve().parents[1]
METRIC_ORDER = [
    "auprc",
    "roc_auc",
    "fraud_recall_at_1pct_fpr",
    "precision_at_0.5",
    "recall_at_0.5",
    "train_loss",
    "test_loss",
    "loss_gap",
]
LATEX_HEADERS = {
    "auprc": "AUPRC",
    "roc_auc": "ROC-AUC",
    "fraud_recall_at_1pct_fpr": "Recall@1\\%FPR",
    "precision_at_0.5": "Prec@0.5",
    "recall_at_0.5": "Rec@0.5",
    "loss_gap": "Loss gap",
}
LATEX_NAMES = {
    "mlp_plain": "MLP (plain)",
    "mlp_regularised": "MLP (regularised)",
    "xgb_reference": "XGBoost (reference)",
}

lg = get_structured_logger("privaud.baselines")


def load_baselines_config(p: Path) -> dict[str, Any]:
    with p.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_quick_overrides(cf: dict[str, Any]) -> dict[str, Any]:
    q = cf["quick"]
    cf["seeds"] = q["seeds"]
    for v in cf["variants"].values():
        if v["kind"] == "mlp":
            v["epochs"] = min(v["epochs"], q["max_epochs"])
        else:
            v["params"]["n_estimators"] = min(v["params"]["n_estimators"], q["max_estimators"])
    return cf


def evaluate_mlp_variant(
    n: str, v: dict[str, Any], df: pd.DataFrame, sp: dict, s: int, cf: dict
) -> dict[str, Any]:
    tl, el, _ = make_torch_dataloaders(df, sp, bs=int(cf["batch_size"]), seed=s)
    o = train_nonprivate_mlp(
        {**v, "name": n, "output_dir": str(ROOT / cf["output_dir"])}, (tl, el), s
    )
    y, p = predict_mlp_probabilities(o.model, el["nonmembers"])
    tr = compute_mean_unweighted_bce(o.model, el["members"])
    te = compute_mean_unweighted_bce(o.model, el["nonmembers"])
    return {
        **compute_utility_metrics(y, p),
        "train_loss": tr,
        "test_loss": te,
        "best_epoch": o.best_epoch,
    }


def evaluate_xgboost_variant(
    n: str, v: dict[str, Any], df: pd.DataFrame, sp: dict, s: int, cf: dict
) -> dict[str, Any]:
    o = train_xgboost_reference(
        {**v, "name": n, "output_dir": str(ROOT / cf["output_dir"])}, df, sp, s
    )
    mb, nm = df.iloc[sp["members"]], df.iloc[sp["nonmembers"]]
    pm = predict_xgboost_probabilities(o.model, mb)
    pn = predict_xgboost_probabilities(o.model, nm)
    y = nm["Class"].to_numpy()
    tr = compute_mean_log_loss(mb["Class"].to_numpy(), pm)
    te = compute_mean_log_loss(y, pn)
    return {
        **compute_utility_metrics(y, pn),
        "train_loss": tr,
        "test_loss": te,
        "best_epoch": o.best_epoch,
    }


def format_mean_std_cell(m: float, s: float) -> str:
    if np.isnan(s):
        return f"{m:.4f}"
    return f"{m:.4f} $\\pm$ {s:.4f}"


def write_baselines_latex_table(ag: dict[str, dict], p: Path, ns: int) -> None:
    ks = list(LATEX_HEADERS)
    hd = " & ".join(["Model", *[LATEX_HEADERS[k] for k in ks]])
    rs = []
    for n, a in ag.items():
        cs = [format_mean_std_cell(a[k]["mean"], a[k]["std"]) for k in ks]
        rs.append(" & ".join([LATEX_NAMES.get(n, n), *cs]) + " \\\\")
    t = "\n".join(
        [
            "\\begin{table*}[t]",
            "\\centering",
            f"\\caption{{Utility on non-members, mean $\\pm$ std over {ns} seed(s). "
            "Loss gap is mean test minus train BCE.}",
            "\\label{tab:baselines}",
            "\\begin{tabular}{l" + "c" * len(ks) + "}",
            "\\toprule",
            hd + " \\\\",
            "\\midrule",
            *rs,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
            "",
        ]
    )
    p.write_text(t, encoding="utf-8")


def run_all_baselines(cp: Path, qk: bool) -> pd.DataFrame:
    cf = load_baselines_config(cp)
    if qk:
        cf = apply_quick_overrides(cf)
    dc = ROOT / cf["data_config"]
    d = load_data_config(dc)
    dp = ROOT / d["path"]
    verify_dataset_checksum(dp, dc)
    df = load_raw_dataset(dp)
    sc = d["splits"]
    rows = []
    for s in cf["seeds"]:
        sp = build_membership_splits(
            df,
            s,
            tf=sc["target_fraction"],
            mf=sc["member_fraction"],
            vf=sc["validation_fraction"],
            od=ROOT / sc["output_dir"],
        )
        for n, v in cf["variants"].items():
            t0 = time.perf_counter()
            if v["kind"] == "mlp":
                r = evaluate_mlp_variant(n, v, df, sp, s, cf)
            else:
                r = evaluate_xgboost_variant(n, v, df, sp, s, cf)
            r["loss_gap"] = r["test_loss"] - r["train_loss"]
            log_structured_event(
                lg,
                "baseline_evaluated",
                model=n,
                seed=s,
                auprc=round(r["auprc"], 5),
                train_loss=round(r["train_loss"], 6),
                test_loss=round(r["test_loss"], 6),
                loss_gap=round(r["loss_gap"], 6),
                seconds=round(time.perf_counter() - t0, 1),
            )
            rows.append({"model": n, "seed": s, **r})
    pr = pd.DataFrame(rows)
    od = ROOT / cf["summary_dir"]
    od.mkdir(parents=True, exist_ok=True)
    sf = "_quick" if qk else ""
    pr.to_csv(od / f"baselines_per_seed{sf}.csv", index=False)
    ag: dict[str, dict] = {}
    out = []
    for n in cf["variants"]:
        rs = [{k: r[k] for k in METRIC_ORDER} for r in rows if r["model"] == n]
        a = aggregate_over_seeds(rs)
        ag[n] = a
        rw: dict[str, Any] = {"model": n, "n_seeds": len(rs)}
        for k in METRIC_ORDER:
            rw[f"{k}_mean"] = a[k]["mean"]
            rw[f"{k}_std"] = a[k]["std"]
        out.append(rw)
        log_structured_event(
            lg,
            "loss_gap_summary",
            model=n,
            train_loss_mean=round(a["train_loss"]["mean"], 6),
            test_loss_mean=round(a["test_loss"]["mean"], 6),
            loss_gap_mean=round(a["loss_gap"]["mean"], 6),
        )
    sm = pd.DataFrame(out)
    sm.to_csv(od / f"baselines{sf}.csv", index=False, float_format="%.6f")
    write_baselines_latex_table(ag, od / f"baselines_table{sf}.tex", len(cf["seeds"]))
    return sm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "baselines.yaml")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run_all_baselines(a.config, a.quick)


if __name__ == "__main__":
    main()

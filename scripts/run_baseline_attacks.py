import argparse
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_curve

from privaud.attacks.evaluate import evaluate_attack
from privaud.attacks.loss_threshold import run_loss_threshold_attack
from privaud.attacks.scores import AttackOutput
from privaud.attacks.shadow import fit_shadow_attack, run_shadow_attack
from privaud.data import (
    build_membership_splits,
    load_data_config,
    load_raw_dataset,
    make_torch_dataloaders,
    verify_dataset_checksum,
)
from privaud.logs import get_structured_logger, log_structured_event
from privaud.metrics import aggregate_over_seeds
from privaud.models import load_fraud_mlp_safetensors
from privaud.plots import (
    FRAUD_COLOR,
    MUTED_COLOR,
    NORMAL_COLOR,
    apply_ieee_figure_style,
    save_figure_png_and_pdf,
)
from privaud.train import train_nonprivate_mlp

ROOT = Path(__file__).resolve().parents[1]
ATTACK_COLORS = {"loss_threshold": NORMAL_COLOR, "shadow": FRAUD_COLOR}
ATTACK_NAMES = {"loss_threshold": "Loss threshold", "shadow": "Shadow model"}
TARGET_STYLES = {"mlp_plain": "-", "mlp_regularised": "--"}
TARGET_NAMES = {"mlp_plain": "plain", "mlp_regularised": "regularised"}
LATEX_COLUMNS = {
    "overall_auc": "AUC",
    "overall_tpr_at_0.1pct_fpr": "TPR@0.1\\%",
    "overall_advantage": "Adv.",
    "fraud_auc": "Fraud AUC",
    "fraud_tpr_at_1pct_fpr": "Fraud TPR@1\\%",
    "normal_auc": "Normal AUC",
    "normal_tpr_at_1pct_fpr": "Normal TPR@1\\%",
}

lg = get_structured_logger("privaud.attacks.run")


def load_yaml_config(p: Path) -> dict[str, Any]:
    with p.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_or_train_target_model(
    n: str, v: dict[str, Any], bc: dict[str, Any], tl: Any, el: Any, s: int
) -> Any:
    p = ROOT / bc["output_dir"] / n / f"seed_{s}.safetensors"
    if p.is_file():
        log_structured_event(lg, "target_loaded", model=n, seed=s, path=str(p))
        return load_fraud_mlp_safetensors(v, p)
    log_structured_event(lg, "target_missing_training", model=n, seed=s)
    return train_nonprivate_mlp(
        {**v, "name": n, "output_dir": str(ROOT / bc["output_dir"])}, (tl, el), s
    ).model


def run_attacks_for_seed(
    df: pd.DataFrame, s: int, ac: dict, bc: dict, dc: dict, qk: bool
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], AttackOutput]]:
    sc = dc["splits"]
    sp = build_membership_splits(
        df,
        s,
        tf=sc["target_fraction"],
        mf=sc["member_fraction"],
        vf=sc["validation_fraction"],
        od=ROOT / sc["output_dir"],
    )
    tl, el, _ = make_torch_dataloaders(df, sp, bs=int(bc["batch_size"]), seed=s)
    mb = el["members"].dataset.tensors
    nm = el["nonmembers"].dataset.tensors
    rows, outs = [], {}
    for n in ac["targets"]:
        v = bc["variants"][n]
        tm = load_or_train_target_model(n, v, bc, tl, el, s)
        for a in ac["attacks"]:
            t0 = time.perf_counter()
            if a == "loss_threshold":
                o = run_loss_threshold_attack(tm, mb, nm)
            else:
                tc = {**v, "name": n}
                if qk:
                    tc["epochs"] = min(int(tc["epochs"]), int(ac["quick"]["max_epochs"]))
                fa = fit_shadow_attack(
                    tc,
                    {**ac["shadow"], "batch_size": bc["batch_size"]},
                    df,
                    sp,
                    s,
                    ROOT / ac["shadow_cache_dir"],
                )
                o = run_shadow_attack(tm, mb, nm, fa)
            r = evaluate_attack(
                o.scores, o.is_member, o.y, float(ac["min_expected_false_positives"])
            )
            log_structured_event(
                lg,
                "attack_evaluated",
                target=n,
                attack=a,
                seed=s,
                auc=round(r["overall_auc"], 4),
                fraud_auc=round(r["fraud_auc"], 4),
                normal_auc=round(r["normal_auc"], 4),
                seconds=round(time.perf_counter() - t0, 1),
            )
            rows.append({"target": n, "attack": a, "seed": s, **r})
            outs[(n, a)] = o
    return rows, outs


def plot_log_scale_roc_curves(outs: dict[tuple[str, str], AttackOutput], od: Path, sf: str) -> None:
    apply_ieee_figure_style()
    f, axs = plt.subplots(1, 3, figsize=(7.16, 2.7))
    for ax, (t, c) in zip(
        axs, (("Overall", None), ("Fraud records", 1), ("Normal records", 0)), strict=True
    ):
        lo = 1.0
        for (n, a), o in outs.items():
            w = np.ones(len(o.y), dtype=bool) if c is None else o.y == c
            fp, tp, _ = roc_curve(o.is_member[w], o.scores[w])
            lo = min(lo, 1.0 / max(int((~o.is_member[w]).sum()), 1))
            k = (fp > 0) & (tp > 0)
            ax.plot(
                fp[k],
                tp[k],
                color=ATTACK_COLORS[a],
                linestyle=TARGET_STYLES.get(n, "-"),
                linewidth=1.2,
                label=f"{ATTACK_NAMES[a]}, {TARGET_NAMES.get(n, n)}",
            )
        g = np.logspace(np.log10(lo), 0, 100)
        ax.plot(g, g, color=MUTED_COLOR, linewidth=0.7, linestyle=":", label="Chance")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, 1)
        ax.set_ylim(lo, 1.05)
        ax.set_title(t)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
    hs, ls = axs[0].get_legend_handles_labels()
    f.legend(hs, ls, loc="lower center", ncol=len(ls), bbox_to_anchor=(0.5, -0.02))
    f.tight_layout(rect=(0, 0.08, 1, 1))
    save_figure_png_and_pdf(f, od, f"baseline_attacks_roc_seed0{sf}")


def format_attack_cell(m: float, s: float) -> str:
    if np.isnan(m):
        return "--"
    if np.isnan(s):
        return f"{m:.3f}"
    return f"{m:.3f} $\\pm$ {s:.3f}"


def write_attacks_latex_table(sm: pd.DataFrame, p: Path, ns: int) -> None:
    ks = list(LATEX_COLUMNS)
    rs = []
    for _, r in sm.iterrows():
        cs = [format_attack_cell(r[f"{k}_mean"], r[f"{k}_std"]) for k in ks]
        nm = f"{ATTACK_NAMES[r['attack']]} / {TARGET_NAMES.get(r['target'], r['target'])}"
        rs.append(" & ".join([nm, *cs]) + " \\\\")
    t = "\n".join(
        [
            "\\begin{table*}[t]",
            "\\centering",
            "\\caption{Membership inference against baseline targets, "
            f"mean $\\pm$ std over {ns} seed(s). "
            "TPR values are at the stated FPR; Adv. is max(TPR $-$ FPR).}",
            "\\label{tab:baseline-attacks}",
            "\\begin{tabular}{l" + "c" * len(ks) + "}",
            "\\toprule",
            " & ".join(["Attack / target", *[LATEX_COLUMNS[k] for k in ks]]) + " \\\\",
            "\\midrule",
            *rs,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
            "",
        ]
    )
    p.write_text(t, encoding="utf-8")


def summarise_attack_rows(rows: list[dict[str, Any]]) -> pd.DataFrame:
    pr = pd.DataFrame(rows)
    ks = [c for c in pr.columns if c not in ("target", "attack", "seed")]
    out = []
    for (n, a), g in pr.groupby(["target", "attack"], sort=False):
        ag = aggregate_over_seeds(g[ks].to_dict("records"))
        rw: dict[str, Any] = {"target": n, "attack": a, "n_seeds": len(g)}
        for k in ks:
            rw[f"{k}_mean"] = ag[k]["mean"]
            rw[f"{k}_std"] = ag[k]["std"]
        out.append(rw)
    return pd.DataFrame(out)


def run_baseline_attacks(cp: Path, qk: bool) -> pd.DataFrame:
    ac = load_yaml_config(cp)
    if qk:
        ac["seeds"] = ac["quick"]["seeds"]
        ac["shadow"]["num_shadows"] = ac["quick"]["num_shadows"]
    bc = load_yaml_config(ROOT / ac["baselines_config"])
    dcp = ROOT / bc["data_config"]
    dc = load_data_config(dcp)
    dp = ROOT / dc["path"]
    verify_dataset_checksum(dp, dcp)
    df = load_raw_dataset(dp)
    rows, o0 = [], {}
    for s in ac["seeds"]:
        r, o = run_attacks_for_seed(df, s, ac, bc, dc, qk)
        rows.extend(r)
        if s == ac["seeds"][0]:
            o0 = o
    sf = "_quick" if qk else ""
    od = ROOT / bc["summary_dir"]
    od.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(od / f"baseline_attacks_per_seed{sf}.csv", index=False)
    sm = summarise_attack_rows(rows)
    sm.to_csv(od / f"baseline_attacks{sf}.csv", index=False, float_format="%.6f")
    write_attacks_latex_table(sm, od / f"baseline_attacks_table{sf}.tex", len(ac["seeds"]))
    plot_log_scale_roc_curves(o0, od, sf)
    log_structured_event(lg, "baseline_attacks_written", output_dir=str(od), seeds=ac["seeds"])
    return sm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "attacks.yaml")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run_baseline_attacks(a.config, a.quick)


if __name__ == "__main__":
    main()

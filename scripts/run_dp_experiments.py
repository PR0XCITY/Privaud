import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from privaud.data import load_data_config, verify_dataset_checksum
from privaud.dp import format_epsilon_label
from privaud.experiments import (
    apply_quick_dp_overrides,
    load_yaml_config,
    run_dp_sweep_over_seeds,
    summarise_mean_and_std,
)
from privaud.logs import get_structured_logger, log_structured_event
from privaud.plots import (
    FRAUD_COLOR,
    MUTED_COLOR,
    NORMAL_COLOR,
    apply_ieee_figure_style,
    save_figure_png_and_pdf,
)

ROOT = Path(__file__).resolve().parents[1]
ATTACK_NAMES = {"loss_threshold": "Loss threshold", "shadow": "Shadow model"}
ATTACK_STYLES = {"loss_threshold": ("-", "o"), "shadow": ("--", "s")}
UTILITY_COLUMNS = {
    "auprc": "AUPRC",
    "roc_auc": "ROC-AUC",
    "fraud_recall_at_1pct_fpr": "Recall@1\\%FPR",
    "noise_multiplier": "$\\sigma$",
}
ATTACK_COLUMNS = {
    "overall_auc": "AUC",
    "overall_tpr_at_0.1pct_fpr": "TPR@0.1\\%",
    "overall_advantage": "Adv.",
    "fraud_auc": "Fraud AUC",
    "fraud_tpr_at_1pct_fpr": "Fraud TPR@1\\%",
    "normal_auc": "Normal AUC",
    "normal_tpr_at_1pct_fpr": "Normal TPR@1\\%",
}

lg = get_structured_logger("privaud.dp.run")


def plot_privacy_utility_tradeoff(us: pd.DataFrame, at: pd.DataFrame, od: Path, sf: str) -> None:
    apply_ieee_figure_style()
    f, axs = plt.subplots(1, 3, figsize=(7.16, 2.5))
    es = list(us["epsilon"])
    x = np.arange(len(es))
    axs[0].errorbar(
        x,
        us["auprc_mean"],
        us["auprc_std"],
        color=NORMAL_COLOR,
        marker="o",
        ms=3,
        lw=1.2,
        capsize=2,
    )
    axs[0].set_title("Fraud detection")
    axs[0].set_ylabel("AUPRC")
    axs[0].set_ylim(0, 1)
    for ax, c, t, co in (
        (axs[1], "fraud", "Attack on fraud records", FRAUD_COLOR),
        (axs[2], "normal", "Attack on normal records", NORMAL_COLOR),
    ):
        for a, g in at.groupby("attack", sort=False):
            ls, mk = ATTACK_STYLES[a]
            ax.errorbar(
                x,
                g[f"{c}_auc_mean"],
                g[f"{c}_auc_std"],
                color=co,
                linestyle=ls,
                marker=mk,
                ms=3,
                lw=1.2,
                capsize=2,
                label=ATTACK_NAMES[a],
            )
        ax.axhline(0.5, color=MUTED_COLOR, linewidth=0.7, linestyle=":", label="Chance")
        ax.set_title(t)
        ax.set_ylabel("Attack AUC")
        ax.set_ylim(0.35, 0.8)
        ax.legend(loc="upper right")
    for ax in axs:
        ax.set_xticks(x, ["$\\infty$" if math.isinf(e) else f"{e:g}" for e in es])
        ax.set_xlabel("Privacy budget $\\varepsilon$ (stronger privacy to the right)")
        ax.xaxis.label.set_size(7)
    f.tight_layout()
    save_figure_png_and_pdf(f, od, f"dp_tradeoff{sf}")


def format_table_cell(m: float, s: float) -> str:
    if math.isnan(m):
        return "--"
    return f"{m:.3f}" if math.isnan(s) else f"{m:.3f} $\\pm$ {s:.3f}"


def write_dp_latex_table(
    sm: pd.DataFrame, cs: dict[str, str], p: Path, cp: str, lb: str, ns: int
) -> None:
    rs = []
    for _, r in sm.iterrows():
        e = "$\\infty$" if math.isinf(r["epsilon"]) else format_epsilon_label(r["epsilon"])
        n = f"{e} / {ATTACK_NAMES[r['attack']]}" if "attack" in sm.columns else e
        vs = [format_table_cell(r[f"{k}_mean"], r[f"{k}_std"]) for k in cs]
        rs.append(" & ".join([n, *vs]) + " \\\\")
    h = "$\\varepsilon$ / attack" if "attack" in sm.columns else "$\\varepsilon$"
    t = "\n".join(
        [
            "\\begin{table*}[t]",
            "\\centering",
            f"\\caption{{{cp}, mean $\\pm$ std over {ns} seed(s), $\\delta = 10^{{-6}}$.}}",
            f"\\label{{{lb}}}",
            "\\begin{tabular}{l" + "c" * len(cs) + "}",
            "\\toprule",
            " & ".join([h, *cs.values()]) + " \\\\",
            "\\midrule",
            *rs,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
            "",
        ]
    )
    p.write_text(t, encoding="utf-8")


def run_dp_experiments(cp: Path, qk: bool) -> None:
    cf = load_yaml_config(cp)
    if qk:
        cf = apply_quick_dp_overrides(cf)
    dcp = ROOT / cf["data_config"]
    dc = load_data_config(dcp)
    verify_dataset_checksum(ROOT / dc["path"], dcp)
    ut, at = run_dp_sweep_over_seeds(cf, dc, ROOT)
    sf = "_quick" if qk else ""
    od = ROOT / cf["summary_dir"]
    od.mkdir(parents=True, exist_ok=True)
    us = summarise_mean_and_std(ut, ["epsilon"])
    sa = summarise_mean_and_std(at, ["epsilon", "attack"])
    ut.to_csv(od / f"dp_utility_per_seed{sf}.csv", index=False)
    at.to_csv(od / f"dp_attacks_per_seed{sf}.csv", index=False)
    us.to_csv(od / f"dp_utility{sf}.csv", index=False, float_format="%.6f")
    sa.to_csv(od / f"dp_attacks{sf}.csv", index=False, float_format="%.6f")
    ns = len(cf["seeds"])
    write_dp_latex_table(
        us, UTILITY_COLUMNS, od / f"dp_utility_table{sf}.tex", "DP-SGD utility", "tab:dp", ns
    )
    write_dp_latex_table(
        sa,
        ATTACK_COLUMNS,
        od / f"dp_attacks_table{sf}.tex",
        "Membership inference against DP-SGD targets",
        "tab:dp-attacks",
        ns,
    )
    plot_privacy_utility_tradeoff(us, sa, od, sf)
    log_structured_event(lg, "dp_results_written", output_dir=str(od), seeds=cf["seeds"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "dp.yaml")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run_dp_experiments(a.config, a.quick)


if __name__ == "__main__":
    main()

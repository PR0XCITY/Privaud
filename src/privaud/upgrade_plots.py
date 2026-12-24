from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from privaud.plots import (
    FRAUD_COLOR,
    LEAKAGE_COLOR,
    MUTED_COLOR,
    NORMAL_COLOR,
    SINGLE_COLUMN_WIDTH,
    apply_single_column_figure_style,
    format_epsilon_tick,
    save_figure_png_and_pdf,
)

BAR_ERROR_STYLE = {"elinewidth": 0.8, "capsize": 2, "ecolor": MUTED_COLOR}


def read_epsilon_from_target(n: str) -> float:
    return float(n.removeprefix("dp_eps_"))


def plot_vulnerability_against_outlierness(p: Path, od: Path) -> None:
    apply_single_column_figure_style()
    with np.load(p, allow_pickle=False) as z:
        x, v, c = z["outlierness"], z["vulnerability"], z["fraud"]
    k = np.isfinite(v)
    f, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH, 2.6))
    for w, q, a, m, h in (
        (k & ~c, NORMAL_COLOR, 0.15, 1.0, "Normal records"),
        (k & c, FRAUD_COLOR, 0.8, 7.0, "Fraud records"),
    ):
        ax.scatter(x[w], v[w], s=m, c=q, alpha=a, linewidths=0, label=h, rasterized=True)
    ax.axhline(0.0, color=MUTED_COLOR, linewidth=0.8, linestyle=":")
    ax.set_xscale("log")
    ax.set_xlabel("Outlierness (10th neighbour distance + log amount)")
    ax.set_ylabel("Vulnerability (RMIA in - out)")
    g = f.legend(loc="outside upper center", ncol=2, markerscale=2)
    for t in g.legend_handles:
        t.set_alpha(1.0)
    save_figure_png_and_pdf(f, od, "fig_vulnerability_outlierness")


def plot_worst_case_leakage(d: pd.DataFrame, od: Path) -> None:
    apply_single_column_figure_style()
    f, ax = plt.subplots(1, 2, figsize=(SINGLE_COLUMN_WIDTH, 2.3), sharey=True)
    for b, a, h in zip(ax, ("rmia", "lira"), ("RMIA", "LiRA"), strict=True):
        w = d[d["attack"] == a]
        es = sorted({read_epsilon_from_target(t) for t in w["target"]}, reverse=True)
        for i, (n, c, k, q) in enumerate(
            (
                ("most_vulnerable", LEAKAGE_COLOR, "D", "Most vulnerable 1%"),
                ("all_records", MUTED_COLOR, "o", "All records"),
            )
        ):
            r = w[w["group"] == n].set_index(
                w[w["group"] == n]["target"].map(read_epsilon_from_target)
            )
            r = r.loc[es]
            b.errorbar(
                np.arange(len(es)) + (i - 0.5) * 0.24,
                100 * r["tpr_at_0.1pct_fpr_mean"],
                100 * r["tpr_at_0.1pct_fpr_std"].fillna(0.0),
                color=c,
                marker=k,
                linestyle="none",
                markersize=4,
                elinewidth=0.8,
                capsize=2,
                label=q if a == "rmia" else None,
            )
        b.axhline(0.1, color=MUTED_COLOR, linewidth=0.8, linestyle=":")
        b.set_xticks(np.arange(len(es)), [format_epsilon_tick(e) for e in es])
        b.grid(False, axis="x")
        b.set_title(h)
        b.set_xlabel("Privacy budget \u03b5")
    ax[0].set_ylabel("TPR at 0.1% FPR (%)")
    ax[0].set_ylim(bottom=-0.01)
    f.legend(loc="outside upper center", ncol=2)
    save_figure_png_and_pdf(f, od, "fig_worst_case_leakage")

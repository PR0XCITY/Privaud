from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from privaud.experiments import summarise_grid_metric
from privaud.plots import (
    FRAUD_COLOR,
    LEAKAGE_COLOR,
    MUTED_COLOR,
    NORMAL_COLOR,
    SINGLE_COLUMN_WIDTH,
    apply_single_column_figure_style,
    format_epsilon_tick,
    format_target_label,
    place_epsilons_on_log_axis,
    save_figure_png_and_pdf,
)

FAMILY_TARGETS = ("mlp_plain", "mlp_regularised", "xgb_target", "xgb_deep")
OUTPUT_TARGETS = ("mlp_plain", "xgb_target", "dp_eps_10")
OUTPUT_BARS = (
    ("full", "rmia", LEAKAGE_COLOR, None, "RMIA, full"),
    ("rounded", "rmia", LEAKAGE_COLOR, "////", "RMIA, rounded"),
    ("full", "lira", FRAUD_COLOR, None, "LiRA, full"),
    ("rounded", "lira", FRAUD_COLOR, "////", "LiRA, rounded"),
    ("label_only", "label_only", MUTED_COLOR, None, "Label only"),
)
AUDIT_AXIS_FLOOR = 0.03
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


def plot_leakage_by_model_family(g: pd.DataFrame, od: Path) -> None:
    apply_single_column_figure_style()
    ts = [t for t in FAMILY_TARGETS if t in set(g["target"])]
    f, ax = plt.subplots(1, 2, figsize=(SINGLE_COLUMN_WIDTH, 2.5))
    x, w = np.arange(len(ts)), 0.36
    for b, k, s, r, h in (
        (ax[0], "auc", 1, 0.5, "RMIA AUC"),
        (ax[1], "tpr_at_1pct_fpr", 100, 1.0, "RMIA TPR at 1% FPR (%)"),
    ):
        for i, (c, n, q) in enumerate(
            ((FRAUD_COLOR, "fraud", "Fraud records"), (NORMAL_COLOR, "normal", "Normal records"))
        ):
            v = np.array([summarise_grid_metric(g, t, "rmia", f"{n}_{k}") for t in ts])
            b.bar(
                x + (i - 0.5) * (w + 0.03),
                s * v[:, 0],
                w,
                yerr=s * np.nan_to_num(v[:, 1]),
                color=c,
                label=q if k == "auc" else None,
                error_kw=BAR_ERROR_STYLE,
            )
        b.axhline(r, color=MUTED_COLOR, linewidth=0.8, linestyle=":")
        b.set_xticks(x, [format_target_label(t).replace(" ", "\n") for t in ts], fontsize=6)
        b.set_ylim(bottom=0)
        b.grid(False, axis="x")
        b.set_title(h)
    f.legend(loc="outside upper center", ncol=2)
    save_figure_png_and_pdf(f, od, "fig_model_family")


def plot_privacy_audit(d: pd.DataFrame, od: Path) -> None:
    apply_single_column_figure_style()
    f, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH, 2.7))
    es = sorted(set(d["epsilon"]), reverse=True)
    x = dict(zip(es, place_epsilons_on_log_axis(es), strict=True))
    fl = AUDIT_AXIS_FLOOR
    q = np.array([min(x.values()), max(v for e, v in x.items() if np.isfinite(e))])
    ax.plot(q, q, color=MUTED_COLOR, linewidth=0.9, linestyle="--", label="Promised \u03b5 (y = x)")
    for i, (n, c, k, h) in enumerate(
        (
            ("all", LEAKAGE_COLOR, "o", "Lower bound, all canaries"),
            ("fraud", FRAUD_COLOR, "D", "Lower bound, fraud canaries"),
        )
    ):
        w = d[d["group"] == n]
        p = np.array([x[e] for e in w["epsilon"]]) * (0.95 if i == 0 else 1.05)
        ax.scatter(
            p, np.maximum(w["epsilon_lower_bound"], fl), s=12, c=c, marker=k, label=h, alpha=0.7
        )
    ax.axhline(fl, color=MUTED_COLOR, linewidth=0.8, linestyle=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(list(x.values()), [format_epsilon_tick(e) for e in x])
    ax.set_yticks([fl, 0.1, 1, 10], ["0", "0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_xlabel("Promised \u03b5 (\u221e = no DP)")
    ax.set_ylabel("Measured lower bound on \u03b5")
    f.legend(loc="outside upper center", ncol=1)
    save_figure_png_and_pdf(f, od, "fig_privacy_audit")


def plot_output_modes(d: pd.DataFrame, od: Path) -> None:
    apply_single_column_figure_style()
    ts = [t for t in OUTPUT_TARGETS if t in set(d["target"])]
    f, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH, 2.6))
    x, w = np.arange(len(ts)), 0.16
    for i, (o, a, c, h, t) in enumerate(OUTPUT_BARS):
        r = d[(d["output"] == o) & (d["attack"] == a)].set_index("target").loc[ts]
        ax.bar(
            x + (i - 2) * (w + 0.01),
            100 * r["fraud_tpr_at_1pct_fpr_mean"],
            w,
            yerr=100 * r["fraud_tpr_at_1pct_fpr_std"].fillna(0.0),
            color=c,
            hatch=h,
            edgecolor="white",
            linewidth=0,
            label=t,
            error_kw=BAR_ERROR_STYLE,
        )
    ax.axhline(1.0, color=MUTED_COLOR, linewidth=0.8, linestyle=":")
    ax.set_xticks(x, [format_target_label(t) for t in ts])
    ax.set_ylim(bottom=0)
    ax.grid(False, axis="x")
    ax.set_ylabel("Fraud TPR at 1% FPR (%)")
    f.legend(loc="outside upper center", ncol=2)
    save_figure_png_and_pdf(f, od, "fig_output_modes")

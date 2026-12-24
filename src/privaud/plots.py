import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from privaud.experiments import build_dp_target_name, summarise_grid_metric

NORMAL_COLOR = "#257de0"
FRAUD_COLOR = "#f47230"
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
GRID_COLOR = "#e5e5e5"
UTILITY_COLOR = "#008a17"
LEAKAGE_COLOR = "#6a4ce2"
SINGLE_COLUMN_WIDTH = 3.5
ATTACK_STYLES = {
    "loss_threshold": ("#f2a600", "o", "-"),
    "shadow": ("#008a17", "s", "--"),
    "lira": ("#ec4647", "^", "-."),
    "rmia": ("#6a4ce2", "D", "-"),
}
ATTACK_LABELS = {
    "loss_threshold": "Loss threshold",
    "shadow": "Shadow",
    "lira": "LiRA",
    "rmia": "RMIA",
}
TARGET_LABELS = {
    "mlp_plain": "MLP plain",
    "mlp_regularised": "MLP regularised",
    "xgb_target": "XGBoost tuned",
    "xgb_deep": "XGBoost deep",
}


def apply_ieee_figure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.edgecolor": MUTED_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "text.color": TEXT_COLOR,
            "xtick.color": MUTED_COLOR,
            "ytick.color": MUTED_COLOR,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.5,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure_png_and_pdf(f: plt.Figure, od: Path, n: str) -> None:
    for e in ("png", "pdf"):
        f.savefig(od / f"{n}.{e}")
    plt.close(f)


def apply_single_column_figure_style() -> None:
    apply_ieee_figure_style()
    mpl.rcParams.update({"savefig.bbox": "standard", "figure.constrained_layout.use": True})


def collect_dp_epsilons(g: pd.DataFrame) -> list[float]:
    return sorted({float(e) for e in g["epsilon"].dropna()}, reverse=True)


def summarise_metric_per_epsilon(
    g: pd.DataFrame, a: str, k: str, es: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    r = [summarise_grid_metric(g, build_dp_target_name(e), a, k) for e in es]
    m, s = np.array([x[0] for x in r]), np.array([x[1] for x in r])
    return m, np.nan_to_num(s, nan=0.0)


def place_epsilons_on_log_axis(es: list[float]) -> np.ndarray:
    f = [e for e in es if math.isfinite(e)]
    t = 2.5 * max(f) if f else 1.0
    return np.array([e if math.isfinite(e) else t for e in es])


def format_epsilon_tick(e: float) -> str:
    return "\u221e" if math.isinf(e) else f"{e:g}"


def format_target_label(n: str) -> str:
    if n.startswith("dp_eps_"):
        e = float(n.removeprefix("dp_eps_"))
        return f"DP \u03b5={format_epsilon_tick(e)}"
    return TARGET_LABELS.get(n, n)


def plot_privacy_utility(g: pd.DataFrame, od: Path) -> None:
    apply_single_column_figure_style()
    es = collect_dp_epsilons(g)
    x = place_epsilons_on_log_axis(es)
    f, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH, 2.6))
    bx = ax.twinx()
    um, us = summarise_metric_per_epsilon(g, "rmia", "utility_auprc", es)
    tm, ts = summarise_metric_per_epsilon(g, "rmia", "overall_tpr_at_0.1pct_fpr", es)
    st = {"linewidth": 1.2, "markersize": 4, "capsize": 2, "elinewidth": 0.8}
    h1 = ax.errorbar(x, um, us, color=UTILITY_COLOR, marker="o", **st)
    h2 = bx.errorbar(x, 100 * tm, 100 * ts, color=LEAKAGE_COLOR, marker="s", linestyle="--", **st)
    h3 = bx.axhline(0.1, color=MUTED_COLOR, linewidth=0.8, linestyle=":")
    ax.set_xscale("log")
    ax.set_xticks(x, [format_epsilon_tick(e) for e in es])
    ax.minorticks_off()
    ax.set_xlabel("Privacy budget \u03b5 (\u221e = no DP)")
    ax.set_ylabel("AUPRC")
    ax.set_ylim(0, 1)
    bx.set_ylabel("RMIA TPR at 0.1% FPR (%)")
    bx.set_ylim(0, max(0.3, 130 * float(np.max(tm + ts))))
    bx.grid(False)
    bx.spines["right"].set_visible(True)
    f.legend(
        [h1, h2, h3],
        ["AUPRC (left)", "RMIA TPR (right)", "Random (right)"],
        loc="outside upper center",
        ncol=3,
        columnspacing=1.0,
        handletextpad=0.5,
    )
    save_figure_png_and_pdf(f, od, "fig_privacy_utility")


def plot_per_class_leakage(g: pd.DataFrame, od: Path) -> None:
    apply_single_column_figure_style()
    es = collect_dp_epsilons(g)
    x, w = np.arange(len(es)), 0.36
    f, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH, 2.4))
    for i, (c, n, h) in enumerate(
        ((FRAUD_COLOR, "fraud", "Fraud records"), (NORMAL_COLOR, "normal", "Normal records"))
    ):
        m, s = summarise_metric_per_epsilon(g, "rmia", f"{n}_tpr_at_1pct_fpr", es)
        ax.bar(
            x + (i - 0.5) * (w + 0.03),
            100 * m,
            w,
            yerr=100 * s if s.any() else None,
            color=c,
            label=h,
            error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": TEXT_COLOR},
        )
    ax.axhline(1.0, color=MUTED_COLOR, linewidth=0.8, linestyle=":", label="Random")
    ax.set_xticks(x, [format_epsilon_tick(e) for e in es])
    ax.set_ylim(bottom=0)
    ax.grid(False, axis="x")
    ax.set_xlabel("Privacy budget \u03b5 (\u221e = no DP)")
    ax.set_ylabel("RMIA TPR at 1% FPR (%)")
    f.legend(loc="outside upper center", ncol=3, columnspacing=1.0, handletextpad=0.5)
    save_figure_png_and_pdf(f, od, "fig_per_class_leakage")


def interpolate_roc_as_step(s: np.ndarray, m: np.ndarray, x: np.ndarray) -> np.ndarray:
    fp, tp, _ = roc_curve(m, s, drop_intermediate=False)
    return tp[np.searchsorted(fp, x, side="right") - 1]


def plot_low_fpr_roc(sd: Path, t: str, ss: list[int], od: Path) -> None:
    apply_single_column_figure_style()
    x = np.logspace(-4, 0, 200)
    f, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH, 3.0))
    for a, (c, _, ls) in ATTACK_STYLES.items():
        r = []
        for s in ss:
            with np.load(sd / f"{t}_{a}_seed{s}.npz", allow_pickle=False) as z:
                r.append(interpolate_roc_as_step(z["scores"], z["is_member"], x))
        y = np.mean(r, axis=0)
        k = y > 0
        ax.plot(x[k], y[k], color=c, linestyle=ls, linewidth=1.3, label=ATTACK_LABELS[a])
    ax.plot(x, x, color=MUTED_COLOR, linewidth=0.8, linestyle=":", label="Random")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-4, 1)
    ax.set_ylim(1e-5, 1.2)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")
    save_figure_png_and_pdf(f, od, "fig_roc_lowfpr")


def plot_attack_comparison(g: pd.DataFrame, ts: list[str], od: Path) -> None:
    apply_single_column_figure_style()
    f, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH, 0.8 + 0.36 * len(ts)))
    for i, (a, (c, k, _)) in enumerate(ATTACK_STYLES.items()):
        r = [summarise_grid_metric(g, t, a, "overall_auc") for t in ts]
        ax.errorbar(
            [v[0] for v in r],
            np.arange(len(ts)) + (i - 1.5) * 0.19,
            xerr=np.nan_to_num([v[1] for v in r], nan=0.0),
            color=c,
            marker=k,
            linestyle="none",
            markersize=4,
            elinewidth=0.8,
            label=ATTACK_LABELS[a],
        )
    ax.axvline(0.5, color=MUTED_COLOR, linewidth=0.8, linestyle=":", label="Random")
    lo, hi = ax.get_xlim()
    ax.set_xlim(min(lo, 0.45), max(hi, 0.55))
    ax.set_yticks(np.arange(len(ts)), [format_target_label(t) for t in ts])
    ax.set_ylim(len(ts) - 0.5, -0.5)
    ax.grid(False, axis="y")
    ax.set_xlabel("Attack AUC (all records)")
    f.legend(loc="outside upper center", ncol=3, columnspacing=1.0, handletextpad=0.3)
    save_figure_png_and_pdf(f, od, "fig_attack_comparison")


def plot_per_class_auc(g: pd.DataFrame, od: Path) -> None:
    apply_single_column_figure_style()
    es = collect_dp_epsilons(g)
    x = np.arange(len(es))
    f, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH, 2.4))
    for d, c, n, k, h in (
        (-0.1, FRAUD_COLOR, "fraud", "o", "Fraud records"),
        (0.1, NORMAL_COLOR, "normal", "s", "Normal records"),
    ):
        m, s = summarise_metric_per_epsilon(g, "rmia", f"{n}_auc", es)
        ax.errorbar(
            x + d,
            m,
            s,
            color=c,
            marker=k,
            linestyle="none",
            markersize=5,
            capsize=2,
            elinewidth=1.0,
            label=h,
        )
    ax.axhline(0.5, color=MUTED_COLOR, linewidth=0.8, linestyle=":", label="Random")
    ax.set_xticks(x, [format_epsilon_tick(e) for e in es])
    ax.set_xlim(-0.5, len(es) - 0.5)
    ax.grid(False, axis="x")
    ax.set_xlabel("Privacy budget \u03b5 (\u221e = no DP)")
    ax.set_ylabel("RMIA attack AUC")
    f.legend(loc="outside upper center", ncol=3, columnspacing=1.0, handletextpad=0.5)
    save_figure_png_and_pdf(f, od, "fig_per_class_auc")

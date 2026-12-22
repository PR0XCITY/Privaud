import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from privaud.data import (
    V_COLUMNS,
    build_membership_splits,
    count_split_classes,
    load_data_config,
    load_raw_dataset,
    verify_dataset_checksum,
)
from privaud.logs import get_structured_logger, log_structured_event

ROOT = Path(__file__).resolve().parents[1]
NORMAL_COLOR = "#257de0"
FRAUD_COLOR = "#f47230"
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
GRID_COLOR = "#e5e5e5"

lg = get_structured_logger("privaud.eda")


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


def plot_class_balance_bar_chart(df: pd.DataFrame, od: Path) -> None:
    c = df["Class"].value_counts().reindex([0, 1]).to_numpy()
    f, ax = plt.subplots(figsize=(3.5, 2.4))
    b = ax.bar(["Normal", "Fraud"], c, color=[NORMAL_COLOR, FRAUD_COLOR], width=0.55)
    ax.set_yscale("log")
    ax.set_ylabel("Transactions (log scale)")
    ax.grid(axis="x", visible=False)
    t = c.sum()
    for r, v in zip(b, c, strict=True):
        ax.annotate(
            f"{v:,}\n({100 * v / t:.3f}%)",
            (r.get_x() + r.get_width() / 2, v),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    ax.set_ylim(top=c.max() * 20)
    save_figure_png_and_pdf(f, od, "class_balance")


def plot_amount_distribution_by_class(df: pd.DataFrame, od: Path) -> None:
    a = df["Amount"].to_numpy() + 1.0
    y = df["Class"].to_numpy()
    e = np.logspace(0, np.log10(a.max()) + 0.05, 50)
    f, ax = plt.subplots(figsize=(3.5, 2.4))
    for k, n, co in ((0, "Normal", NORMAL_COLOR), (1, "Fraud", FRAUD_COLOR)):
        ax.hist(a[y == k], bins=e, density=True, histtype="step", linewidth=1.4, color=co, label=n)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Amount + 1 (log scale)")
    ax.set_ylabel("Density (log scale)")
    ax.legend(loc="upper right")
    save_figure_png_and_pdf(f, od, "amount_by_class")


def plot_top_feature_correlations_with_class(df: pd.DataFrame, od: Path, k: int = 10) -> dict:
    r = df[V_COLUMNS].corrwith(df["Class"])
    t = r.reindex(r.abs().sort_values(ascending=False).index[:k])
    f, ax = plt.subplots(figsize=(3.5, 2.8))
    ys = np.arange(len(t))[::-1]
    ax.barh(ys, t.to_numpy(), color=NORMAL_COLOR, height=0.6)
    ax.set_yticks(ys, t.index)
    ax.axvline(0, color=MUTED_COLOR, linewidth=0.6)
    ax.set_xlabel("Pearson correlation with Class")
    ax.grid(axis="y", visible=False)
    for yy, v in zip(ys, t.to_numpy(), strict=True):
        ax.annotate(
            f"{v:+.3f}",
            (v, yy),
            xytext=(3 if v >= 0 else -3, 0),
            textcoords="offset points",
            ha="left" if v >= 0 else "right",
            va="center",
            fontsize=6.5,
        )
    m = np.abs(t.to_numpy()).max() * 1.35
    ax.set_xlim(-m, m * 0.5 if (t < 0).all() else m)
    save_figure_png_and_pdf(f, od, "top_feature_correlations")
    return {n: round(float(v), 6) for n, v in t.items()}


def build_eda_statistics(df: pd.DataFrame, h: str, sp: dict, tc: dict) -> dict:
    n = len(df)
    nf = int(df["Class"].sum())
    return {
        "rows": n,
        "frauds": nf,
        "normals": n - nf,
        "fraud_rate": round(nf / n, 6),
        "sha256": h,
        "split_seed": 0,
        "split_counts_seed_0": count_split_classes(df, sp),
        "top10_v_correlation_with_class": tc,
    }


def run_exploratory_data_analysis(cp: Path) -> Path:
    cf = load_data_config(cp)
    dp = ROOT / cf["path"]
    h = verify_dataset_checksum(dp, cp)
    df = load_raw_dataset(dp)
    sc = cf["splits"]
    sp = build_membership_splits(
        df,
        0,
        tf=sc["target_fraction"],
        mf=sc["member_fraction"],
        vf=sc["validation_fraction"],
        od=ROOT / sc["output_dir"],
    )
    od = ROOT / "results" / "summary" / "eda"
    od.mkdir(parents=True, exist_ok=True)
    apply_ieee_figure_style()
    plot_class_balance_bar_chart(df, od)
    plot_amount_distribution_by_class(df, od)
    tc = plot_top_feature_correlations_with_class(df, od)
    st = build_eda_statistics(df, h, sp, tc)
    op = od / "eda_stats.json"
    op.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
    log_structured_event(lg, "eda_written", output_dir=str(od))
    return op


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "data.yaml")
    a = ap.parse_args()
    run_exploratory_data_analysis(a.config)


if __name__ == "__main__":
    main()

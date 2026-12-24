import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

from privaud.experiments import (
    build_dp_target_name,
    collect_target_utility,
    order_grid_targets,
    summarise_grid_metric,
)


def run_paired_class_test(g: pd.DataFrame, t: str, a: str, k: str) -> dict[str, Any]:
    d = g[(g["target"] == t) & (g["attack"] == a)].sort_values("seed")
    x, y = d[f"fraud_{k}"].to_numpy(float), d[f"normal_{k}"].to_numpy(float)
    w = np.isfinite(x) & np.isfinite(y)
    x, y = x[w], y[w]
    n = len(x)
    if n == 0:
        nan = math.nan
        return {"target": t, "n": 0, "fraud": nan, "normal": nan, "diff": nan, "p": nan}
    v = x - y
    p = float(ttest_rel(x, y).pvalue) if n > 1 and v.std() > 0 else math.nan
    return {
        "target": t,
        "n": n,
        "fraud": float(x.mean()),
        "normal": float(y.mean()),
        "diff": float(v.mean()),
        "p": p,
    }


def adjust_p_values_with_holm(ps: list[float]) -> list[float]:
    o = [math.nan] * len(ps)
    ix = sorted((p, i) for i, p in enumerate(ps) if not math.isnan(p))
    c = 0.0
    for j, (p, i) in enumerate(ix):
        c = max(c, min(1.0, p * (len(ix) - j)))
        o[i] = c
    return o


def find_near_random_epsilon(ms: dict[float, float], lm: float) -> float | None:
    b = None
    for e in sorted(ms):
        if math.isnan(ms[e]) or ms[e] > lm:
            break
        b = e
    return b


def compute_auprc_loss_against_no_dp(g: pd.DataFrame, e: float) -> tuple[float, float, int]:
    u = collect_target_utility(g).pivot(index="seed", columns="target", values="utility_auprc")
    n, t = build_dp_target_name(math.inf), build_dp_target_name(e)
    if n not in u or t not in u:
        return math.nan, math.nan, 0
    v = (u[n] - u[t]).dropna().to_numpy()
    s = float(v.std(ddof=1)) if len(v) > 1 else math.nan
    return (float(v.mean()) if len(v) else math.nan), s, len(v)


def format_number(v: float, d: int = 3) -> str:
    return "n/a" if math.isnan(v) else f"{v:.{d}f}"


def format_mean_std(m: float, s: float, d: int = 3) -> str:
    return format_number(m, d) if math.isnan(s) else f"{m:.{d}f} \u00b1 {s:.{d}f}"


def format_p_value(p: float) -> str:
    if math.isnan(p):
        return "n/a"
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def format_epsilon_text(e: float) -> str:
    return "inf (no DP)" if math.isinf(e) else f"{e:g}"


def write_class_section(g: pd.DataFrame, a: str, k: str, h: str, sg: float) -> list[str]:
    ts = order_grid_targets(g)
    rs = [run_paired_class_test(g, t, a, k) for t in ts]
    hs = adjust_p_values_with_holm([r["p"] for r in rs])
    o = [
        f"### {h}",
        "",
        "| Target | Seeds | Fraud | Normal | Fraud - normal | p | p (Holm) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r, q in zip(rs, hs, strict=True):
        o.append(
            f"| {r['target']} | {r['n']} | {format_number(r['fraud'], 4)} "
            f"| {format_number(r['normal'], 4)} | {format_number(r['diff'], 4)} "
            f"| {format_p_value(r['p'])} | {format_p_value(q)} |"
        )
    nt = sum(not math.isnan(q) for q in hs)
    up = [r["target"] for r in rs if r["diff"] > 0]
    o += ["", f"- Mean fraud value is higher than normal for {len(up)} of {len(rs)} targets."]
    if nt == 0:
        o.append("- No p-value: the paired test needs at least two seeds. No significance claim.")
        return [*o, ""]
    sp = [r["target"] for r, q in zip(rs, hs, strict=True) if q < sg and r["diff"] > 0]
    sn = [r["target"] for r, q in zip(rs, hs, strict=True) if q < sg and r["diff"] < 0]
    o.append(
        f"- Fraud significantly higher (Holm p < {sg:g}): {', '.join(sp) or 'none'}. "
        f"Normal significantly higher: {', '.join(sn) or 'none'}."
    )
    return [*o, ""]


def write_epsilon_section(g: pd.DataFrame, fc: dict[str, Any]) -> list[str]:
    a, b, r = fc["attack"], float(fc["random_baseline"]), float(fc["near_random_ratio"])
    es = sorted({float(e) for e in g["epsilon"].dropna()}, reverse=True)
    k = "overall_tpr_at_0.1pct_fpr"
    ms = {e: summarise_grid_metric(g, build_dp_target_name(e), a, k) for e in es}
    o = [
        f"## 2. When is {a.upper()} TPR at 0.1% FPR near random?",
        "",
        f'Random baseline: {b:g}. "Near random" means the mean is at most {r:g} times that '
        f"({b * r:g}), at that epsilon and every smaller one tested.",
        "",
        "| Epsilon | TPR at 0.1% FPR | Ratio to random | AUPRC | AUPRC lost vs no DP |",
        "|---|---|---|---|---|",
    ]
    for e in es:
        u = summarise_grid_metric(g, build_dp_target_name(e), a, "utility_auprc")
        d = compute_auprc_loss_against_no_dp(g, e)
        o.append(
            f"| {format_epsilon_text(e)} | {format_mean_std(*ms[e], 5)} "
            f"| {format_number(ms[e][0] / b, 2)} | {format_mean_std(*u)} "
            f"| {format_mean_std(d[0], d[1])} |"
        )
    n = find_near_random_epsilon({e: v[0] for e, v in ms.items()}, b * r)
    o.append("")
    if n is None:
        return [*o, "- No tested epsilon satisfies this criterion.", ""]
    if math.isinf(n):
        o.append(
            "- The TPR is already near random without DP (epsilon = inf) and at every smaller "
            "epsilon tested, so no drop caused by DP is shown by this metric."
        )
        return [*o, ""]
    m, s, c = compute_auprc_loss_against_no_dp(g, n)
    o += [
        f"- Largest epsilon meeting the criterion: {n:g} "
        f"(TPR {format_mean_std(*ms[n], 5)}, {format_number(ms[n][0] / b, 2)} times random).",
        f"- AUPRC lost at epsilon {n:g} relative to epsilon = inf: "
        f"{format_mean_std(m, s)} over {c} seed(s).",
    ]
    return [*o, ""]


def build_findings_markdown(g: pd.DataFrame, fc: dict[str, Any]) -> str:
    a, ss = fc["attack"], sorted(int(s) for s in g["seed"].unique())
    nr = sorted(int(n) for n in g["num_references"].unique())
    o = [
        "# Findings",
        "",
        f"Computed from {len(g)} grid rows: {len(ss)} seed(s) {ss}, "
        f"{g['target'].nunique()} targets, {g['attack'].nunique()} attacks, "
        f"reference models per attack {nr}. Values are mean \u00b1 std over seeds.",
        "",
    ]
    if len(ss) < 2:
        o += ["**Single seed: no std, no p-values. Pipeline check only, not a result.**", ""]
    o += [
        f"## 1. Does fraud leak more than normal? ({a.upper()})",
        "",
        "Two-sided paired t-test across seeds, Holm-adjusted over targets. Seeds re-split the "
        "same dataset, so runs are not fully independent and p-values are approximate.",
        "",
    ]
    sg = float(fc["significance"])
    o += write_class_section(g, a, "tpr_at_1pct_fpr", "TPR at 1% FPR (random = 0.01)", sg)
    o += write_class_section(g, a, "auc", "AUC (random = 0.5)", sg)
    o += write_epsilon_section(g, fc)
    return "\n".join(o)

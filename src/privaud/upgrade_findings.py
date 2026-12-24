import math
from collections.abc import Sequence
from typing import Any

import pandas as pd

from privaud.experiments import summarise_grid_metric
from privaud.findings import format_epsilon_text, format_mean_std, format_number
from privaud.plots import format_target_label

FAMILY = ("mlp_plain", "mlp_regularised", "xgb_target", "xgb_deep")
OUTPUT_LABELS = {
    "full": "Full probability",
    "rounded": "Rounded to 2 decimals",
    "label_only": "Top label only",
}
ATTACK_NAMES = {"rmia": "RMIA", "lira": "LiRA", "label_only": "Label-only"}


def write_markdown_table(hd: Sequence[str], rs: Sequence[Sequence[str]]) -> list[str]:
    o = ["| " + " | ".join(hd) + " |", "|" + "---|" * len(hd)]
    return [*o, *("| " + " | ".join(r) + " |" for r in rs), ""]


def pick_summary_cell(r: pd.Series, k: str, s: float = 1.0, d: int = 3) -> str:
    return format_mean_std(s * float(r[f"{k}_mean"]), s * float(r[f"{k}_std"]), d)


def write_exposed_records_section(
    top: pd.DataFrame, co: pd.DataFrame, wc: pd.DataFrame, share: float
) -> list[str]:
    nf = int(top["fraud"].sum())
    o = [
        "## 3. Worst-case records",
        "",
        "Vulnerability of a record = its mean RMIA score in runs that trained on it minus its mean "
        "score in runs that did not, over the target and reference models of every seed at "
        "epsilon = inf. 95% intervals bootstrap the runs. The top records are chosen by this same "
        "value, so their intervals are optimistic. The held-out test below is not affected.",
        "",
        f"- {nf} of the {len(top)} most exposed records are fraud.",
        "",
    ]
    es = [c for c in top.columns if c.startswith("vulnerability_eps_")]
    hd = ["Row", "Class", "Vulnerability", "95% CI", "Outlierness"]
    hd += [f"At epsilon {c.removeprefix('vulnerability_eps_')}" for c in es]
    rs = [
        [
            str(int(r["record"])),
            "fraud" if r["fraud"] else "normal",
            format_number(r["vulnerability"], 4),
            f"{format_number(r['ci_low'], 4)} to {format_number(r['ci_high'], 4)}",
            format_number(r["outlierness"], 2),
            *[format_number(r[c], 4) for c in es],
        ]
        for _, r in top.iterrows()
    ]
    o += write_markdown_table(hd, rs)
    o += [
        "Outlierness = distance to the 10th nearest member of the same class (scaled features, "
        "averaged over seeds) plus log(1 + Amount). Spearman correlation with vulnerability:",
        "",
    ]
    rs = [
        [r["group"], r["measure"], str(int(r["n_records"])), format_number(r["spearman"], 3)]
        for _, r in co.iterrows()
    ]
    o += write_markdown_table(["Records", "Measure", "n", "Spearman"], rs)
    ev = int(wc["n_seeds"].max())
    o += [
        f"### Held-out worst case (top {100 * share:g}%, chosen on other seeds)",
        "",
        f"Records are selected on seeds 0-2 at each epsilon and attacked on {ev} unseen seeds, "
        "pooling the target and reference models of a seed. A top-score tie counts as a false "
        "positive, so RMIA (a rank against 10,000 records) can reach 0 TPR when several "
        "non-members tie at 1.0. LiRA scores are continuous.",
        "",
    ]
    rs = []
    for _, r in wc.iterrows():
        e = float(r["target"].removeprefix("dp_eps_"))
        rs.append(
            [
                format_epsilon_text(e),
                ATTACK_NAMES[r["attack"]],
                r["group"].replace("_", " "),
                pick_summary_cell(r, "auc"),
                pick_summary_cell(r, "tpr_at_0.1pct_fpr", 100),
                pick_summary_cell(r, "tpr_at_1pct_fpr", 100, 2),
                format_number(r["nonmembers_at_top_score"], 1),
            ]
        )
    hd = ["Epsilon", "Attack", "Group", "AUC", "TPR at 0.1% FPR (%)", "TPR at 1% FPR (%)"]
    return [*o, *write_markdown_table([*hd, "Non-members tied at top"], rs)]


def write_model_family_section(g: pd.DataFrame) -> list[str]:
    rs = []
    for t in FAMILY:
        if t not in set(g["target"]):
            continue
        m, sd = summarise_grid_metric(g, t, "rmia", "fraud_tpr_at_1pct_fpr")
        rs.append(
            [
                format_target_label(t),
                format_mean_std(*summarise_grid_metric(g, t, "rmia", "utility_auprc")),
                format_mean_std(*summarise_grid_metric(g, t, "rmia", "fraud_auc")),
                format_mean_std(*summarise_grid_metric(g, t, "rmia", "normal_auc")),
                format_mean_std(*summarise_grid_metric(g, t, "lira", "fraud_auc")),
                format_mean_std(100 * m, 100 * sd, 2),
            ]
        )
    hd = [
        "Model",
        "AUPRC",
        "RMIA fraud AUC",
        "RMIA normal AUC",
        "LiRA fraud AUC",
        "RMIA fraud TPR at 1% FPR (%)",
    ]
    return ["## 4. Model family", "", *write_markdown_table(hd, rs)]


def write_retest_lines(d: pd.DataFrame) -> list[str]:
    e, n = float(d["epsilon"].iloc[0]), int(d["runs"].max())
    rs = [
        [
            r["group"],
            f"{r['k_plus']} / {r['k_minus']}",
            f"{r['correct']} of {r['guesses']}",
            format_number(r["pooled_lower_bound"]),
            format_number(r["pooled_lower_bound_corrected"]),
        ]
        for _, r in d.iterrows()
    ]
    hd = ["Canaries", "Guessed in / out per run", "Correct", "Pooled bound", "Corrected bound"]
    return [
        f"### Re-test at epsilon {e:g}",
        "",
        "Added after an uncorrected bound passed the promise. Guess settings were fixed before "
        f"training, with {n} new models, new canary draws and new noise.",
        "",
        *write_markdown_table(hd, rs),
    ]


def write_audit_section(d: pd.DataFrame, rt: pd.DataFrame | None = None) -> list[str]:
    n = int(d["settings_tried"].max())
    rs = [
        [
            format_epsilon_text(float(r["epsilon"])),
            r["group"],
            f"{r['canaries_mean']:.0f}",
            format_mean_std(r["lower_bound_mean"], r["lower_bound_std"]),
            format_number(r["lower_bound_max"]),
            format_number(r["lower_bound_corrected_max"]),
            format_mean_std(r["attack_auc_mean"], r["attack_auc_std"]),
        ]
        for _, r in d.iterrows()
    ]
    hd = ["Promised epsilon", "Canaries", "n", "Lower bound", "Largest seed", "Largest corrected"]
    hd.append("Canary AUC")
    w = d[d["epsilon"].map(math.isfinite)]
    b = w[w["lower_bound_max"] > w["epsilon"]]
    c = bool((w["lower_bound_corrected_max"] > w["epsilon"]).any())
    v = "; ".join(
        f"{r['lower_bound_max']:.3f} at promised epsilon {r['epsilon']:g} ({r['group']} canaries)"
        for _, r in b.iterrows()
    )
    return [
        "## 5. Privacy audit",
        "",
        "One-run audit: each canary joins the training set with probability 0.5 and RMIA guesses "
        "which ones did. Each value is a measured lower bound on epsilon (95% test per setting), "
        "never an estimate of epsilon itself. A bound of 0 means this audit found no evidence of "
        "leakage, not that there is none.",
        "",
        *write_markdown_table(hd, rs),
        f"- Each bound is the largest over up to {n} guess-count settings. This is a multiple "
        "comparison choice without correction, so the joint confidence is below 95%. The corrected "
        "column divides the 5% level by the number of settings (Bonferroni).",
        "- The binomial test ignores delta (1e-6), whose effect at this canary count is small.",
        "- Uncorrected bound above the promised epsilon in any DP run: "
        f"{f'YES, {v}' if v else 'no'}.",
        f"- Corrected bound above the promised epsilon in any DP run: {'YES' if c else 'no'}.",
        "",
        *([] if rt is None else write_retest_lines(rt)),
    ]


def write_output_modes_section(d: pd.DataFrame) -> list[str]:
    rs = [
        [
            format_target_label(r["target"]),
            OUTPUT_LABELS[r["output"]],
            ATTACK_NAMES[r["attack"]],
            pick_summary_cell(r, "fraud_auc"),
            pick_summary_cell(r, "fraud_tpr_at_1pct_fpr", 100, 2),
            pick_summary_cell(r, "overall_tpr_at_0.1pct_fpr", 100),
        ]
        for _, r in d.iterrows()
    ]
    hd = ["Model", "API returns", "Attack", "Fraud AUC", "Fraud TPR at 1% FPR (%)"]
    c = 100 * float(d["decisions_changed_if_client_thresholds_rounded_mean"].max())
    return [
        "## 6. Output hardening",
        "",
        *write_markdown_table([*hd, "Overall TPR at 0.1% FPR (%)"], rs),
        "- Label-only scores take few distinct values, so many records tie at the top and TPR at a "
        "low FPR falls to 0. Compare label-only by AUC.",
        "- Utility cost of rounding and of label-only: zero for the bank's own decision, which is "
        "made on the unrounded score before anything is returned. A client that ranks by the "
        "returned score does lose detail.",
        f"- If a client re-applied the 0.5 threshold to the rounded score, at most {c:.4f}% of "
        "decisions would change (mean over seeds, worst model).",
        "",
    ]


def build_upgrade_markdown(g: pd.DataFrame, fs: dict[str, Any]) -> str:
    o: list[str] = []
    if "top" in fs:
        o += write_exposed_records_section(fs["top"], fs["correlation"], fs["worst"], fs["share"])
    o += write_model_family_section(g)
    if "audit" in fs:
        o += write_audit_section(fs["audit"], fs.get("retest"))
    if "outputs" in fs:
        o += write_output_modes_section(fs["outputs"])
    return "\n".join(o)

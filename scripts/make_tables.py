import argparse
import math
from pathlib import Path

import pandas as pd

from privaud.experiments import (
    load_grid_config,
    load_grid_results,
    order_grid_targets,
    summarise_grid_metric,
)
from privaud.logs import get_structured_logger, log_structured_event
from privaud.plots import ATTACK_LABELS, TARGET_LABELS

ROOT = Path(__file__).resolve().parents[1]
UTILITY_COLUMNS = {
    "utility_auprc": ("AUPRC", 1),
    "utility_roc_auc": ("ROC-AUC", 1),
    "utility_fraud_recall_at_1pct_fpr": ("Recall@1\\%FPR", 1),
}
ATTACK_COLUMNS = {
    "overall_auc": ("AUC", 1),
    "overall_tpr_at_0.1pct_fpr": ("TPR@0.1\\%FPR (\\%)", 100),
    "overall_advantage": ("Advantage", 1),
}
CLASS_COLUMNS = {
    "fraud_auc": ("Fraud AUC", 1),
    "normal_auc": ("Normal AUC", 1),
    "fraud_tpr_at_1pct_fpr": ("Fraud TPR@1\\%FPR (\\%)", 100),
    "normal_tpr_at_1pct_fpr": ("Normal TPR@1\\%FPR (\\%)", 100),
}

lg = get_structured_logger("privaud.tables")


def format_latex_target(n: str) -> str:
    if n.startswith("dp_eps_"):
        e = float(n.removeprefix("dp_eps_"))
        return "DP $\\varepsilon=" + ("\\infty" if math.isinf(e) else f"{e:g}") + "$"
    return TARGET_LABELS.get(n, n)


def format_latex_cell(m: float, s: float, k: int) -> str:
    if math.isnan(m):
        return "--"
    c = f"{k * m:.3f}"
    return c if math.isnan(s) else f"{c} $\\pm$ {k * s:.3f}"


def build_latex_table(
    g: pd.DataFrame, cs: dict[str, tuple[str, int]], ats: list[str], cp: str, lb: str, sa: bool
) -> str:
    rs = []
    for i, t in enumerate(order_grid_targets(g)):
        if sa and i:
            rs.append("\\midrule")
        for j, a in enumerate(ats):
            v = [
                format_latex_cell(*summarise_grid_metric(g, t, a, k), x) for k, (_, x) in cs.items()
            ]
            h = [format_latex_target(t) if j == 0 else ""]
            rs.append(" & ".join([*h, *([ATTACK_LABELS[a]] if sa else []), *v]) + " \\\\")
    hd = ["Target", *(["Attack"] if sa else []), *[n for n, _ in cs.values()]]
    e = "table*" if sa else "table"
    return "\n".join(
        [
            f"\\begin{{{e}}}[t]",
            "\\centering",
            f"\\caption{{{cp} Mean $\\pm$ std over {g['seed'].nunique()} seed(s).}}",
            f"\\label{{{lb}}}",
            "\\begin{tabular}{" + "l" * (2 if sa else 1) + "c" * len(cs) + "}",
            "\\toprule",
            " & ".join(hd) + " \\\\",
            "\\midrule",
            *rs,
            "\\bottomrule",
            "\\end{tabular}",
            f"\\end{{{e}}}",
            "",
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "grid.yaml")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    cf = load_grid_config(a.config, ROOT, a.quick)
    g = load_grid_results(cf["grid_csv"])
    od = cf["tables_dir"]
    od.mkdir(parents=True, exist_ok=True)
    at = list(cf["attacks"])
    ts = {
        "table_utility": (UTILITY_COLUMNS, at[:1], "Fraud detection utility per target.", False),
        "table_attacks": (ATTACK_COLUMNS, at, "Membership inference on all records.", True),
        "table_per_class": (CLASS_COLUMNS, at, "Membership inference per class.", True),
    }
    for n, (c, k, h, s) in ts.items():
        lb = "tab:" + n.removeprefix("table_").replace("_", "-")
        (od / f"{n}.tex").write_text(build_latex_table(g, c, k, h, lb, s), encoding="utf-8")
    log_structured_event(lg, "tables_written", output_dir=str(od), files=sorted(ts))


if __name__ == "__main__":
    main()

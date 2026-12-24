import argparse
from pathlib import Path

from privaud.experiments import load_grid_config, load_grid_results, order_grid_targets
from privaud.logs import get_structured_logger, log_structured_event
from privaud.plots import (
    plot_attack_comparison,
    plot_low_fpr_roc,
    plot_per_class_auc,
    plot_per_class_leakage,
    plot_privacy_utility,
)

ROOT = Path(__file__).resolve().parents[1]

lg = get_structured_logger("privaud.figures")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "grid.yaml")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    cf = load_grid_config(a.config, ROOT, a.quick)
    g = load_grid_results(cf["grid_csv"])
    od = cf["figures_dir"]
    od.mkdir(parents=True, exist_ok=True)
    t = cf["roc_target"]
    plot_privacy_utility(g, od)
    plot_per_class_leakage(g, od)
    plot_per_class_auc(g, od)
    plot_low_fpr_roc(
        cf["scores_dir"], t, sorted(int(s) for s in g.loc[g["target"] == t, "seed"].unique()), od
    )
    plot_attack_comparison(g, order_grid_targets(g), od)
    log_structured_event(
        lg, "figures_written", output_dir=str(od), files=sorted(p.name for p in od.glob("fig_*"))
    )


if __name__ == "__main__":
    main()

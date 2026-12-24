import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from privaud.experiments import load_grid_config, load_grid_results
from privaud.findings import build_findings_markdown
from privaud.logs import get_structured_logger, log_structured_event
from privaud.upgrade_findings import build_upgrade_markdown
from privaud.vulnerability import load_vulnerability_config

ROOT = Path(__file__).resolve().parents[1]

lg = get_structured_logger("privaud.findings")


def load_upgrade_summaries(quick: bool) -> dict[str, Any]:
    vc = load_vulnerability_config(ROOT / "configs" / "vulnerability.yaml", ROOT, quick)
    ns = {
        "top": "top_exposed",
        "correlation": "vulnerability_correlation",
        "worst": "worst_case",
        "audit": "audit",
        "retest": "audit_retest",
        "outputs": "output_modes",
    }
    fs = {k: vc["summary_dir"] / f"{n}.csv" for k, n in ns.items()}
    o: dict[str, Any] = {k: pd.read_csv(p) for k, p in fs.items() if p.is_file()}
    return {**o, "share": float(vc["top_share"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "grid.yaml")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    cf = load_grid_config(a.config, ROOT, a.quick)
    p = cf["findings_path"]
    p.parent.mkdir(parents=True, exist_ok=True)
    g = load_grid_results(cf["grid_csv"])
    t = build_findings_markdown(g, cf["findings"])
    u = build_upgrade_markdown(g, load_upgrade_summaries(a.quick))
    p.write_text(f"{t}\n{u}", encoding="utf-8")
    log_structured_event(lg, "findings_written", path=str(p), rows=len(g))


if __name__ == "__main__":
    main()

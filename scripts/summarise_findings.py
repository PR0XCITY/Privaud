import argparse
from pathlib import Path

from privaud.experiments import load_grid_config, load_grid_results
from privaud.findings import build_findings_markdown
from privaud.logs import get_structured_logger, log_structured_event

ROOT = Path(__file__).resolve().parents[1]

lg = get_structured_logger("privaud.findings")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "grid.yaml")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    cf = load_grid_config(a.config, ROOT, a.quick)
    p = cf["findings_path"]
    p.parent.mkdir(parents=True, exist_ok=True)
    g = load_grid_results(cf["grid_csv"])
    p.write_text(build_findings_markdown(g, cf["findings"]), encoding="utf-8")
    log_structured_event(lg, "findings_written", path=str(p), rows=len(g))


if __name__ == "__main__":
    main()

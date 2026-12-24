import argparse
from pathlib import Path

from privaud.data import verify_dataset_checksum
from privaud.experiments import load_grid_config
from privaud.logs import get_structured_logger, log_structured_event
from privaud.output_modes import (
    load_output_modes_config,
    run_output_mode_grid,
    summarise_output_modes,
)

ROOT = Path(__file__).resolve().parents[1]

lg = get_structured_logger("privaud.output_modes")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "output_modes.yaml")
    ap.add_argument("--grid-config", type=Path, default=ROOT / "configs" / "grid.yaml")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--quick", action="store_true")
    g.add_argument("--full", action="store_true")
    a = ap.parse_args()
    gc = load_grid_config(a.grid_config, ROOT)
    oc = load_output_modes_config(a.config, ROOT, a.quick)
    verify_dataset_checksum(gc["data_path"], gc["data_config"])
    d = run_output_mode_grid(gc, oc)
    oc["summary_dir"].mkdir(parents=True, exist_ok=True)
    d.to_csv(oc["summary_dir"] / "output_modes_per_seed.csv", index=False)
    summarise_output_modes(d).to_csv(oc["summary_dir"] / "output_modes.csv", index=False)
    log_structured_event(lg, "output_modes_finished", rows=len(d))


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path

from privaud.data import verify_dataset_checksum
from privaud.experiments import load_grid_config, run_experiment_grid

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "grid.yaml")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--quick", action="store_true")
    g.add_argument("--full", action="store_true")
    a = ap.parse_args()
    cf = load_grid_config(a.config, ROOT, a.quick)
    verify_dataset_checksum(cf["data_path"], cf["data_config"])
    run_experiment_grid(cf)


if __name__ == "__main__":
    main()

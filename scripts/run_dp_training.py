import argparse
from pathlib import Path

import yaml

from privaud.data import load_data_config, verify_dataset_checksum
from privaud.experiments import (
    run_dp_jobs_in_parallel,
    summarise_dp_sweep,
    summarise_dp_utility,
)
from privaud.logs import get_structured_logger, log_structured_event

ROOT = Path(__file__).resolve().parents[1]

lg = get_structured_logger("privaud.dp.run")


def run_dp_training(cp: Path, sw: bool) -> None:
    with cp.open(encoding="utf-8") as f:
        cf = yaml.safe_load(f)
    dcp = ROOT / cf["data_config"]
    dc = load_data_config(dcp)
    dp = ROOT / dc["path"]
    verify_dataset_checksum(dp, dcp)
    od = ROOT / cf["summary_dir"]
    od.mkdir(parents=True, exist_ok=True)
    cf["output_dir"] = str(ROOT / cf["output_dir"])
    nw = int(cf["workers"])
    if sw:
        g = cf["sweep"]
        js = [
            ({**cf, "max_grad_norm": float(c), "lr": float(r)}, s, float(g["epsilon"]))
            for c in g["max_grad_norm"]
            for r in g["lr"]
            for s in cf["seeds"]
        ]
        t = summarise_dp_sweep(run_dp_jobs_in_parallel(dp, dc["splits"], js, True, nw))
        t.to_csv(od / "dp_sweep.csv", index=False, float_format="%.6f")
        b = t.iloc[0]
        log_structured_event(
            lg, "dp_sweep_best", max_grad_norm=b["max_grad_norm"], lr=b["lr"], epsilon=g["epsilon"]
        )
        return
    js = [(cf, s, float(e)) for e in cf["epsilons"] for s in cf["seeds"]]
    r = run_dp_jobs_in_parallel(dp, dc["splits"], js, False, nw)
    r.to_csv(od / "dp_utility_per_seed.csv", index=False)
    summarise_dp_utility(r).to_csv(od / "dp_utility.csv", index=False, float_format="%.6f")
    log_structured_event(lg, "dp_utility_written", output_dir=str(od))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "dp.yaml")
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    run_dp_training(a.config, a.sweep)


if __name__ == "__main__":
    main()

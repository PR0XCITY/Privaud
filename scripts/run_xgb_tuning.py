import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from privaud.data import load_data_config, load_raw_dataset, verify_dataset_checksum
from privaud.experiments import build_dp_loaders, load_yaml_config
from privaud.logs import get_structured_logger, log_structured_event
from privaud.xgb_model import evaluate_tuning_settings, summarise_tuning

ROOT = Path(__file__).resolve().parents[1]

lg = get_structured_logger("privaud.xgb.tuning")


def tune_one_seed(p: Path, cf: dict[str, Any], sc: dict[str, Any], s: int) -> list[dict[str, Any]]:
    return evaluate_tuning_settings(
        cf["tuning"], build_dp_loaders(load_raw_dataset(p), cf, sc, s), s
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "xgb.yaml")
    a = ap.parse_args()
    cf = load_yaml_config(a.config)
    dc = load_data_config(ROOT / cf["data_config"])
    p = ROOT / dc["path"]
    verify_dataset_checksum(p, ROOT / cf["data_config"])
    with ProcessPoolExecutor(max_workers=int(cf["workers"])) as ex:
        fs = [ex.submit(tune_one_seed, p, cf, dc["splits"], s) for s in cf["seeds"]]
        d = summarise_tuning(pd.DataFrame([r for f in fs for r in f.result()]))
    d.to_csv(ROOT / cf["summary_dir"] / "xgb_tuning.csv", index=False)
    log_structured_event(lg, "xgb_tuning_finished", best=d.iloc[0].to_dict())


if __name__ == "__main__":
    main()

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from privaud.attacks.evaluate import evaluate_attack
from privaud.attacks.rmia import collect_rmia_signals, compute_offline_rmia_scores
from privaud.attacks.scores import stack_member_nonmember_labels
from privaud.attacks.shadow import build_shared_reference_config, train_or_load_reference_models
from privaud.data import (
    build_membership_splits,
    load_data_config,
    load_raw_dataset,
    make_torch_dataloaders,
    verify_dataset_checksum,
)
from privaud.logs import get_structured_logger, log_structured_event
from privaud.models import load_fraud_mlp_safetensors

ROOT = Path(__file__).resolve().parents[1]
TARGET, SEED = "mlp_plain", 0

lg = get_structured_logger("privaud.attacks.crosscheck")


def load_yaml_config(p: Path) -> dict[str, Any]:
    with p.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_privacy_meter_attacks_module(d: Path) -> Any:
    sp = importlib.util.spec_from_file_location("privacy_meter_attacks", d / "attacks.py")
    if sp is None or sp.loader is None:
        raise FileNotFoundError(f"no privacy_meter attacks.py in {d}")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def run_rmia_crosscheck(d: Path, cm: str) -> None:
    ac = load_yaml_config(ROOT / "configs" / "attacks.yaml")
    bc = load_yaml_config(ROOT / ac["baselines_config"])
    dcp = ROOT / bc["data_config"]
    dc = load_data_config(dcp)
    dp = ROOT / dc["path"]
    verify_dataset_checksum(dp, dcp)
    df = load_raw_dataset(dp)
    sc = dc["splits"]
    sp = build_membership_splits(
        df,
        SEED,
        tf=sc["target_fraction"],
        mf=sc["member_fraction"],
        vf=sc["validation_fraction"],
        od=None,
    )
    _, el, _ = make_torch_dataloaders(df, sp, bs=int(bc["batch_size"]), seed=SEED)
    mb, nm = el["members"].dataset.tensors, el["nonmembers"].dataset.tensors
    tc = {**bc["variants"][TARGET], "name": TARGET}
    tm = load_fraud_mlp_safetensors(
        tc, ROOT / bc["output_dir"] / TARGET / f"seed_{SEED}.safetensors"
    )
    rc = build_shared_reference_config(ac, int(bc["batch_size"]))
    rs = train_or_load_reference_models(tc, rc, df, sp, SEED, ROOT / ac["shadow_cache_dir"])
    sg = collect_rmia_signals(tm, mb, nm, df, sp, rs)
    a, k = float(ac["rmia"]["offline_a"]), len(rs.models)
    im, y = stack_member_nonmember_labels(mb, nm)
    ax = np.vstack([sg.reference_x, sg.target_x]).T
    az = np.vstack([sg.reference_z, sg.target_z]).T
    ms = np.zeros_like(ax, dtype=bool)
    ms[:, k] = im
    pm = load_privacy_meter_attacks_module(d)
    b = 2000
    so = np.concatenate(
        [pm.run_rmia(k, ax[i : i + b], az, ms[i : i + b], k, a) for i in range(0, len(ax), b)]
    )
    ss = compute_offline_rmia_scores(sg, a, 1.0)
    me = float(ac["min_expected_false_positives"])
    r = {
        "status": "ran",
        "target": TARGET,
        "seed": SEED,
        "num_references": k,
        "population_size": len(rs.population),
        "offline_a": a,
        "gamma": 1.0,
        "privacy_meter_commit": cm,
        "scope": "same target, reference models and confidences; checks the RMIA scoring only",
        "privaud": evaluate_attack(ss, im, y, me),
        "privacy_meter": evaluate_attack(so, im, y, me),
        "max_abs_score_difference": float(np.abs(ss - so).max()),
    }
    r = {
        n: {i: None if j != j else j for i, j in v.items()} if isinstance(v, dict) else v
        for n, v in r.items()
    }
    p = ROOT / bc["summary_dir"] / "crosscheck.json"
    p.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    log_structured_event(lg, "crosscheck_written", path=str(p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--privacy-meter-dir", type=Path, required=True)
    ap.add_argument("--privacy-meter-commit", required=True)
    a = ap.parse_args()
    run_rmia_crosscheck(a.privacy_meter_dir, a.privacy_meter_commit)


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path

from privaud.audit import (
    check_bounds_respect_promise,
    load_audit_config,
    run_audit_retest,
    run_privacy_audit,
    summarise_audit_retest,
    summarise_privacy_audit,
)
from privaud.data import verify_dataset_checksum
from privaud.experiments import load_grid_config
from privaud.logs import get_structured_logger, log_structured_event

ROOT = Path(__file__).resolve().parents[1]

lg = get_structured_logger("privaud.audit")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "audit.yaml")
    ap.add_argument("--grid-config", type=Path, default=ROOT / "configs" / "grid.yaml")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--quick", action="store_true")
    g.add_argument("--full", action="store_true")
    g.add_argument("--retest", action="store_true")
    a = ap.parse_args()
    gc = load_grid_config(a.grid_config, ROOT)
    ac = load_audit_config(a.config, ROOT, a.quick)
    verify_dataset_checksum(gc["data_path"], gc["data_config"])
    ac["summary_dir"].mkdir(parents=True, exist_ok=True)
    if a.retest:
        r = summarise_audit_retest(run_audit_retest(gc, ac), float(ac["significance"]))
        r.to_csv(ac["summary_dir"] / "audit_retest.csv", index=False)
        log_structured_event(lg, "audit_retest_finished", rows=r.to_dict("records"))
        return
    d = run_privacy_audit(gc, ac)
    d.sort_values(["epsilon", "seed", "group"], ascending=[False, True, True]).to_csv(
        ac["summary_dir"] / "audit_per_seed.csv", index=False
    )
    summarise_privacy_audit(d).to_csv(ac["summary_dir"] / "audit.csv", index=False)
    check_bounds_respect_promise(d)
    log_structured_event(lg, "audit_finished", rows=len(d))


if __name__ == "__main__":
    main()

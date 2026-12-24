import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import privaud.experiments as experiments_module
from privaud.experiments import (
    append_grid_rows_atomically,
    expand_grid_targets,
    load_grid_config,
    order_grid_targets,
    read_grid_rows,
    run_experiment_grid,
)
from privaud.findings import (
    adjust_p_values_with_holm,
    build_findings_markdown,
    find_near_random_epsilon,
    run_paired_class_test,
)
from privaud.plots import interpolate_roc_as_step

ROOT = Path(__file__).resolve().parents[1]
FINDINGS_CFG = {
    "attack": "rmia",
    "random_baseline": 0.001,
    "near_random_ratio": 1.5,
    "significance": 0.05,
}


@pytest.fixture
def tiny_grid_config(tmp_path: Path, synthetic_csv: Path) -> dict[str, Any]:
    cf = load_grid_config(ROOT / "configs" / "grid.yaml", ROOT, True)
    cf.update(
        {
            "workers": 1,
            "epsilons": [5.0],
            "targets": ["mlp_plain", "dp"],
            "data_path": synthetic_csv,
            "grid_csv": tmp_path / "raw" / "grid.csv",
            "scores_dir": tmp_path / "scores",
            "reference_dir": tmp_path / "references",
        }
    )
    cf["baselines"].update({"batch_size": 32, "output_dir": str(tmp_path / "models")})
    cf["baselines"]["variants"]["mlp_plain"]["epochs"] = 2
    cf["dp"].update({"batch_size": 32, "epochs": 2, "output_dir": str(tmp_path / "models")})
    cf["attack_settings"]["references"]["population_size"] = 20
    return cf


def build_synthetic_grid(tl: dict[float, float]) -> pd.DataFrame:
    r = np.random.default_rng(0)
    return pd.DataFrame(
        [
            {
                "seed": s,
                "target": f"dp_eps_{e:g}",
                "attack": "rmia",
                "epsilon": e,
                "num_references": 8,
                "utility_auprc": (0.7 if math.isinf(e) else 0.6) + 0.01 * s,
                "utility_roc_auc": 0.9,
                "utility_fraud_recall_at_1pct_fpr": 0.8,
                "overall_tpr_at_0.1pct_fpr": t,
                "fraud_tpr_at_1pct_fpr": 0.2 + 0.01 * r.random(),
                "normal_tpr_at_1pct_fpr": 0.01,
                "fraud_auc": 0.7 + 0.01 * r.random(),
                "normal_auc": 0.5,
            }
            for e, t in tl.items()
            for s in range(5)
        ]
    )


def test_grid_config_covers_all_targets_and_seeds() -> None:
    cf = load_grid_config(ROOT / "configs" / "grid.yaml", ROOT)
    assert [t["target"] for t in expand_grid_targets(cf)] == [
        "mlp_plain",
        "mlp_regularised",
        "dp_eps_inf",
        "dp_eps_10",
        "dp_eps_5",
        "dp_eps_2",
        "dp_eps_1",
        "dp_eps_0.5",
        "xgb_target",
        "xgb_deep",
    ]
    assert cf["seeds"] == [0, 1, 2, 3, 4]
    q = load_grid_config(ROOT / "configs" / "grid.yaml", ROOT, True)
    assert q["grid_csv"] != cf["grid_csv"]
    assert q["attack_settings"]["references"]["num_references"] == 2


def test_grid_runs_then_resumes_only_missing_rows(
    tiny_grid_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    cf = tiny_grid_config
    g = run_experiment_grid(cf)
    assert len(g) == 8
    assert not g.duplicated(["seed", "target", "attack"]).any()
    assert order_grid_targets(g) == ["mlp_plain", "dp_eps_5"]
    assert len(list(cf["scores_dir"].glob("mlp_plain_*_seed0.npz"))) == 4
    w = (g["target"] == "dp_eps_5") & (g["attack"] == "lira")
    g[~w].to_csv(cf["grid_csv"], index=False)
    cl: list[tuple[str, list[str]]] = []
    rj = experiments_module.run_grid_job

    def record_grid_job(c: dict, s: int, t: dict, a: list[str]) -> list[dict]:
        cl.append((t["target"], a))
        return rj(c, s, t, a)

    monkeypatch.setattr(experiments_module, "run_grid_job", record_grid_job)
    h = run_experiment_grid(cf)
    assert cl == [("dp_eps_5", ["lira"])]
    ks = ["target", "attack"]
    a, b = g.sort_values(ks), h.sort_values(ks)
    np.testing.assert_allclose(a["overall_auc"], b["overall_auc"])
    run_experiment_grid(cf)
    assert len(cl) == 1
    cf["attack_settings"]["rmia"]["gamma"] = 2.0
    with pytest.raises(ValueError, match="different configuration"):
        run_experiment_grid(cf)


def test_xgboost_targets_run_through_every_attack(tiny_grid_config: dict[str, Any]) -> None:
    cf = tiny_grid_config
    cf["targets"] = ["xgb_target"]
    cf["xgb"]["output_dir"] = str(cf["reference_dir"] / "targets")
    cf["xgb"]["variants"]["xgb_target"]["params"].update({"n_estimators": 20, "n_jobs": 1})
    g = run_experiment_grid(cf)
    assert sorted(g["attack"]) == ["lira", "loss_threshold", "rmia", "shadow"]
    assert g["overall_auc"].between(0, 1).all()
    assert len(list(cf["reference_dir"].rglob("shadow_*.ubj"))) == 2


def test_append_preserves_existing_rows(tmp_path: Path) -> None:
    p = tmp_path / "raw" / "g.csv"
    append_grid_rows_atomically(p, [{"seed": 0, "epsilon": math.inf}])
    append_grid_rows_atomically(p, [{"seed": 1, "epsilon": None}])
    d = read_grid_rows(p)
    assert d["seed"].tolist() == [0, 1]
    assert math.isinf(d["epsilon"][0])
    assert math.isnan(d["epsilon"][1])


def test_near_random_epsilon_requires_all_smaller_epsilons() -> None:
    assert find_near_random_epsilon({math.inf: 0.01, 5: 0.0012, 1: 0.001}, 0.0015) == 5
    assert find_near_random_epsilon({math.inf: 0.01, 5: 0.0012, 1: 0.002}, 0.0015) is None
    assert find_near_random_epsilon({math.inf: 0.001, 1: 0.001}, 0.0015) == math.inf


def test_findings_report_computed_numbers_only() -> None:
    g = build_synthetic_grid({math.inf: 0.01, 5.0: 0.0012, 1.0: 0.001})
    r = run_paired_class_test(g, "dp_eps_5", "rmia", "tpr_at_1pct_fpr")
    assert r["n"] == 5
    assert r["p"] < 0.001
    t = build_findings_markdown(g, FINDINGS_CFG)
    assert "Largest epsilon meeting the criterion: 5 " in t
    assert "relative to epsilon = inf: 0.100 \u00b1 0.000 over 5 seed(s)" in t
    n = build_findings_markdown(build_synthetic_grid({math.inf: 0.001, 1.0: 0.001}), FINDINGS_CFG)
    assert "already near random without DP" in n
    o = build_findings_markdown(g[g["seed"] == 0], FINDINGS_CFG)
    assert "needs at least two seeds" in o
    assert "significantly" not in o


def test_holm_adjustment_matches_hand_computation() -> None:
    a = adjust_p_values_with_holm([0.01, 0.04, math.nan, 0.03])
    np.testing.assert_allclose([a[0], a[1], a[3]], [0.03, 0.06, 0.06])
    assert math.isnan(a[2])


def test_step_roc_never_exceeds_requested_fpr() -> None:
    m = np.array([True, True, False, False])
    s = np.array([4.0, 2.0, 3.0, 1.0])
    y = interpolate_roc_as_step(s, m, np.array([0.1, 0.5, 1.0]))
    np.testing.assert_allclose(y, [0.5, 1.0, 1.0])

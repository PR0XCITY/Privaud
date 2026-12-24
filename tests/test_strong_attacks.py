from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_curve

import privaud.attacks.shadow as shadow_module
from privaud.attacks.evaluate import compute_tpr_at_fixed_fpr
from privaud.attacks.lira import compute_offline_lira_scores, run_lira_attack
from privaud.attacks.loss_threshold import run_loss_threshold_attack
from privaud.attacks.rmia import RmiaSignals, compute_offline_rmia_scores, run_rmia_attack
from privaud.attacks.scores import AttackOutput
from privaud.attacks.shadow import fit_shadow_attack, train_or_load_reference_models
from privaud.data import V_COLUMNS, build_membership_splits, make_torch_dataloaders
from privaud.dp import train_dp_mlp
from privaud.train import train_nonprivate_mlp

TARGET_CFG = {"name": "overfit", "hidden": [128], "dropout": 0.0, "lr": 0.003, "epochs": 60}
REFERENCE_CFG = {"num_shadows": 8, "batch_size": 32, "population_size": 200}
LOW_FPR = 0.02


def build_mixed_difficulty_frame(n: int = 2400, seed: int = 5) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    y = (r.random(n) < 0.3).astype(np.int64)
    v = r.normal(size=(n, len(V_COLUMNS)))
    v[:, 0] += np.where(y == 1, 1.0, -1.0) * r.exponential(2.0, size=n)
    df = pd.DataFrame(v, columns=V_COLUMNS)
    df.insert(0, "Time", np.sort(r.uniform(0, 172_800, size=n)))
    df["Amount"] = r.lognormal(3.0, 1.2, size=n)
    df["Class"] = y
    return df


def run_all_low_fpr_attacks(cd: Path) -> dict[str, AttackOutput]:
    df = build_mixed_difficulty_frame()
    sp = build_membership_splits(df, 0, od=None)
    tl, el, _ = make_torch_dataloaders(df, sp, bs=32, seed=0)
    m = train_nonprivate_mlp(TARGET_CFG, (tl, el), 0).model
    mb, nm = el["members"].dataset.tensors, el["nonmembers"].dataset.tensors
    rs = train_or_load_reference_models(TARGET_CFG, REFERENCE_CFG, df, sp, 0, cd)
    return {
        "loss": run_loss_threshold_attack(m, mb, nm),
        "lira": run_lira_attack(m, mb, nm, df, sp, rs),
        "rmia": run_rmia_attack(m, mb, nm, df, sp, rs, 0.3, 1.0),
    }


@pytest.fixture(scope="module")
def attack_outputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, AttackOutput]:
    return run_all_low_fpr_attacks(tmp_path_factory.mktemp("references"))


def compute_low_fpr_tpr(o: AttackOutput) -> float:
    fp, tp, _ = roc_curve(o.is_member, o.scores)
    return compute_tpr_at_fixed_fpr(fp, tp, LOW_FPR)


@pytest.mark.parametrize("n", ["lira", "rmia"])
def test_strong_attacks_beat_loss_threshold_at_low_fpr(
    attack_outputs: dict[str, AttackOutput], n: str
) -> None:
    assert compute_low_fpr_tpr(attack_outputs[n]) > compute_low_fpr_tpr(attack_outputs["loss"])


def test_scores_are_deterministic_for_fixed_seed(
    attack_outputs: dict[str, AttackOutput], tmp_path: Path
) -> None:
    o = run_all_low_fpr_attacks(tmp_path)
    for n, a in attack_outputs.items():
        np.testing.assert_array_equal(o[n].scores, a.scores)


def test_reference_models_never_touch_target_rows(
    tmp_path: Path, synthetic_frame: pd.DataFrame
) -> None:
    sp = build_membership_splits(synthetic_frame, 0, od=None)
    tc, sc = {**TARGET_CFG, "epochs": 1}, {**REFERENCE_CFG, "population_size": 20}
    rs = train_or_load_reference_models(tc, sc, synthetic_frame, sp, 0, tmp_path)
    tg = np.concatenate([sp["members"], sp["validation"], sp["nonmembers"]])
    assert len(rs.population) == 20
    assert np.isin(rs.population, sp["reference"]).all()
    for s in rs.splits:
        u = np.concatenate([s["members"], s["validation"]])
        assert np.isin(u, sp["reference"]).all()
        assert np.intersect1d(u, tg).size == 0
        assert np.intersect1d(u, rs.population).size == 0
    bad = {**sp, "reference": np.append(sp["reference"], sp["members"][0])}
    with pytest.raises(ValueError, match="overlaps"):
        train_or_load_reference_models(tc, sc, synthetic_frame, bad, 0, tmp_path)


def test_shadow_attack_reuses_reference_models(
    tmp_path: Path, synthetic_frame: pd.DataFrame
) -> None:
    sp = build_membership_splits(synthetic_frame, 0, od=None)
    tc, sc = {**TARGET_CFG, "epochs": 2}, {**REFERENCE_CFG, "population_size": 20}
    rs = train_or_load_reference_models(tc, sc, synthetic_frame, sp, 0, tmp_path)
    a = fit_shadow_attack(tc, {**sc, "num_shadows": 4}, synthetic_frame, sp, 0, tmp_path)
    assert rs.trained == 8
    assert a.trained_shadows == 0
    assert a.loaded_shadows == 4
    assert a.cache_dir == rs.cache_dir


def test_dp_target_gets_dp_reference_models(
    tmp_path: Path, synthetic_frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    sp = build_membership_splits(synthetic_frame, 0, od=None)
    tc = {**TARGET_CFG, "epochs": 2, "delta": 1e-6, "max_grad_norm": 1.0, "pos_weight": 5.0}
    sc = {**REFERENCE_CFG, "num_shadows": 2, "population_size": 20}
    es: list[float] = []

    def record_dp_training(*a: object) -> object:
        es.append(a[3])
        return train_dp_mlp(*a)

    monkeypatch.setattr(shadow_module, "train_dp_mlp", record_dp_training)
    a = train_or_load_reference_models(tc, sc, synthetic_frame, sp, 0, tmp_path, 5.0)
    assert es == [5.0, 5.0]
    b = train_or_load_reference_models(tc, sc, synthetic_frame, sp, 0, tmp_path, 1.0)
    c = train_or_load_reference_models(tc, sc, synthetic_frame, sp, 0, tmp_path)
    d = train_or_load_reference_models(tc, sc, synthetic_frame, sp, 0, tmp_path, float("inf"))
    assert es == [5.0, 5.0, 1.0, 1.0]
    assert len({a.cache_dir, b.cache_dir, c.cache_dir}) == 3
    assert d.cache_dir == c.cache_dir
    assert d.trained == 0


def test_lira_score_matches_one_sided_gaussian_test() -> None:
    zr = np.array([[0.0, 10.0], [2.0, 14.0]])
    s = compute_offline_lira_scores(np.array([1.0, 12.0]), zr, "per_example")
    np.testing.assert_allclose(s, np.log(2.0))
    g = compute_offline_lira_scores(np.array([3.0, 13.0]), zr, "global")
    assert g[0] > g[1] > np.log(2.0)
    with pytest.raises(ValueError):
        compute_offline_lira_scores(np.array([1.0, 12.0]), zr[:1])
    with pytest.raises(ValueError):
        compute_offline_lira_scores(np.array([1.0, 12.0]), zr, "other")


def test_rmia_score_matches_pairwise_definition() -> None:
    r = np.random.default_rng(0)
    g = RmiaSignals(r.random(50), r.random(70), r.random((3, 50)), r.random((3, 70)))
    for a, k in ((0.3, 1.0), (0.7, 1.5)):
        rx = g.target_x / (0.5 * ((1 + a) * g.reference_x.mean(axis=0) + 1 - a))
        rz = g.target_z / (0.5 * ((1 + a) * g.reference_z.mean(axis=0) + 1 - a))
        e = (rx[:, None] / rz[None, :] > k).mean(axis=1)
        np.testing.assert_allclose(compute_offline_rmia_scores(g, a, k), e)

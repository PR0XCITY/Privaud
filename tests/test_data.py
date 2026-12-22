from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from privaud.data import (
    SPLIT_NAMES,
    DatasetChecksumError,
    DatasetSchemaError,
    build_feature_scaler,
    build_membership_splits,
    load_membership_splits,
    load_raw_dataset,
    make_torch_dataloaders,
    verify_dataset_checksum,
)

SEEDS = [0, 1, 2, 3, 4]


def test_load_raw_dataset_accepts_valid_schema(synthetic_csv: Path) -> None:
    df = load_raw_dataset(synthetic_csv)
    assert df.shape == (240, 31)
    assert int(df["Class"].sum()) == 40


def test_load_raw_dataset_rejects_missing_column(
    tmp_path: Path, synthetic_frame: pd.DataFrame
) -> None:
    p = tmp_path / "bad.csv"
    synthetic_frame.drop(columns=["V7"]).to_csv(p, index=False)
    with pytest.raises(DatasetSchemaError, match="V7"):
        load_raw_dataset(p)


def test_load_raw_dataset_rejects_bad_class_values(
    tmp_path: Path, synthetic_frame: pd.DataFrame
) -> None:
    p = tmp_path / "bad.csv"
    synthetic_frame.assign(Class=synthetic_frame["Class"].replace({1: 2})).to_csv(p, index=False)
    with pytest.raises(DatasetSchemaError, match="Class"):
        load_raw_dataset(p)


def test_load_raw_dataset_rejects_nan(tmp_path: Path, synthetic_frame: pd.DataFrame) -> None:
    p = tmp_path / "bad.csv"
    d = synthetic_frame.copy()
    d.loc[3, "V2"] = np.nan
    d.to_csv(p, index=False)
    with pytest.raises(DatasetSchemaError, match="NaN"):
        load_raw_dataset(p)


def test_load_raw_dataset_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_raw_dataset(tmp_path / "absent.csv")


def test_checksum_written_on_first_run_then_verified(
    synthetic_csv: Path, data_config: Path
) -> None:
    h = verify_dataset_checksum(synthetic_csv, data_config)
    assert yaml.safe_load(data_config.read_text(encoding="utf-8"))["checksum"] == h
    assert verify_dataset_checksum(synthetic_csv, data_config) == h


def test_checksum_mismatch_raises(synthetic_csv: Path, data_config: Path) -> None:
    verify_dataset_checksum(synthetic_csv, data_config)
    synthetic_csv.write_text(synthetic_csv.read_text() + "\n", encoding="utf-8")
    with pytest.raises(DatasetChecksumError):
        verify_dataset_checksum(synthetic_csv, data_config)


@pytest.mark.parametrize("s", SEEDS)
def test_splits_are_disjoint_and_cover_all_rows(synthetic_frame: pd.DataFrame, s: int) -> None:
    sp = build_membership_splits(synthetic_frame, s, od=None)
    a = np.concatenate([sp[k] for k in SPLIT_NAMES])
    assert len(a) == len(np.unique(a)) == len(synthetic_frame)


@pytest.mark.parametrize("s", SEEDS)
def test_stratification_keeps_fraud_in_every_split(synthetic_frame: pd.DataFrame, s: int) -> None:
    sp = build_membership_splits(synthetic_frame, s, od=None)
    y = synthetic_frame["Class"].to_numpy()
    r = y.mean()
    for k in SPLIT_NAMES:
        assert y[sp[k]].sum() >= 1
        if k != "validation":
            assert abs(y[sp[k]].mean() - r) < 0.03


def test_split_sizes_follow_fractions(synthetic_frame: pd.DataFrame) -> None:
    sp = build_membership_splits(synthetic_frame, 0, od=None)
    assert len(sp["reference"]) == 120
    assert len(sp["nonmembers"]) == 60
    assert len(sp["members"]) + len(sp["validation"]) == 60
    assert len(sp["validation"]) == 6


def test_same_seed_gives_same_splits(synthetic_frame: pd.DataFrame) -> None:
    a = build_membership_splits(synthetic_frame, 3, od=None)
    b = build_membership_splits(synthetic_frame, 3, od=None)
    c = build_membership_splits(synthetic_frame, 4, od=None)
    for k in SPLIT_NAMES:
        np.testing.assert_array_equal(a[k], b[k])
    assert not np.array_equal(a["members"], c["members"])


def test_splits_saved_and_reloaded(tmp_path: Path, synthetic_frame: pd.DataFrame) -> None:
    sp = build_membership_splits(synthetic_frame, 2, od=tmp_path)
    ld = load_membership_splits(tmp_path / "seed_2.npz")
    for k in SPLIT_NAMES:
        assert ld[k].dtype.kind == "i"
        np.testing.assert_array_equal(sp[k], ld[k])


def test_scaler_fitted_on_members_only(synthetic_frame: pd.DataFrame) -> None:
    sp = build_membership_splits(synthetic_frame, 0, od=None)
    _, el, sc = make_torch_dataloaders(synthetic_frame, sp, bs=32)
    ms = build_feature_scaler(synthetic_frame.iloc[sp["members"]])
    fs = build_feature_scaler(synthetic_frame)
    np.testing.assert_allclose(sc.mu, ms.mu)
    np.testing.assert_allclose(sc.sd, ms.sd)
    assert not np.allclose(sc.mu, fs.mu)
    x = sc.transform_features(synthetic_frame.iloc[sp["members"]])
    np.testing.assert_allclose(x.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(x.std(axis=0), 1.0, atol=1e-4)
    assert len(el["nonmembers"].dataset) == len(sp["nonmembers"])


def test_scaler_applies_log1p_to_amount(synthetic_frame: pd.DataFrame) -> None:
    sc = build_feature_scaler(synthetic_frame)
    np.testing.assert_allclose(sc.mu[-1], np.log1p(synthetic_frame["Amount"]).mean())


def test_train_loader_is_seeded_and_shapes_match(synthetic_frame: pd.DataFrame) -> None:
    sp = build_membership_splits(synthetic_frame, 1, od=None)
    a, _, _ = make_torch_dataloaders(synthetic_frame, sp, bs=16, seed=5)
    b, _, _ = make_torch_dataloaders(synthetic_frame, sp, bs=16, seed=5)
    xa, ya = next(iter(a))
    xb, _ = next(iter(b))
    assert xa.shape == (16, 30)
    assert ya.shape == (16,)
    assert np.array_equal(xa.numpy(), xb.numpy())

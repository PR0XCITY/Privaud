import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from privaud.logs import get_structured_logger, log_structured_event

V_COLUMNS = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = ["Time", *V_COLUMNS, "Amount"]
EXPECTED_COLUMNS = [*FEATURE_COLUMNS, "Class"]
SPLIT_NAMES = ("members", "validation", "nonmembers", "reference")
DEFAULT_CONFIG_PATH = Path("configs/data.yaml")

lg = get_structured_logger("privaud.data")


class DatasetSchemaError(ValueError):
    pass


class DatasetChecksumError(ValueError):
    pass


def load_data_config(p: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    with Path(p).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_raw_dataset_schema(df: pd.DataFrame) -> None:
    c = list(df.columns)
    if c != EXPECTED_COLUMNS:
        ms = sorted(set(EXPECTED_COLUMNS) - set(c))
        ex = sorted(set(c) - set(EXPECTED_COLUMNS))
        raise DatasetSchemaError(
            f"expected {len(EXPECTED_COLUMNS)} columns {EXPECTED_COLUMNS}, got {len(c)}; "
            f"missing={ms} unexpected={ex}"
        )
    nn = [k for k in c if not pd.api.types.is_numeric_dtype(df[k])]
    if nn:
        raise DatasetSchemaError(f"non numeric columns: {nn}")
    na = int(df.isna().sum().sum())
    if na:
        raise DatasetSchemaError(f"dataset contains {na} NaN values")
    bv = sorted(set(np.unique(df["Class"].to_numpy())) - {0, 1})
    if bv:
        raise DatasetSchemaError(f"Class must be in {{0, 1}}, found {bv}")


def load_raw_dataset(path: Path | str) -> pd.DataFrame:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"dataset not found at {p}")
    df = pd.read_csv(p)
    validate_raw_dataset_schema(df)
    df["Class"] = df["Class"].astype(np.int64)
    log_structured_event(
        lg, "dataset_loaded", rows=len(df), frauds=int(df["Class"].sum()), path=str(p)
    )
    return df


def compute_file_sha256(p: Path | str) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def verify_dataset_checksum(path: Path | str, config_path: Path | str = DEFAULT_CONFIG_PATH) -> str:
    cp = Path(config_path)
    cf = load_data_config(cp)
    h = compute_file_sha256(path)
    ex = cf.get("checksum")
    if not ex:
        cf["checksum"] = h
        with cp.open("w", encoding="utf-8") as f:
            yaml.safe_dump(cf, f, sort_keys=False)
        log_structured_event(
            lg, "checksum_recorded_first_run", logging.WARNING, sha256=h, config=str(cp)
        )
        return h
    if ex != h:
        raise DatasetChecksumError(f"sha256 mismatch for {path}: expected {ex}, got {h}")
    log_structured_event(lg, "checksum_verified", sha256=h)
    return h


def build_membership_splits(
    df: pd.DataFrame,
    seed: int,
    tf: float = 0.5,
    mf: float = 0.5,
    vf: float = 0.1,
    od: Path | str | None = Path("results/splits"),
) -> dict[str, np.ndarray]:
    ix = np.arange(len(df))
    y = df["Class"].to_numpy()
    tg, rf = train_test_split(ix, train_size=tf, stratify=y, random_state=seed)
    mb, nm = train_test_split(tg, train_size=mf, stratify=y[tg], random_state=seed + 1)
    tr, va = train_test_split(mb, test_size=vf, stratify=y[mb], random_state=seed + 2)
    s = {
        "members": np.sort(tr),
        "validation": np.sort(va),
        "nonmembers": np.sort(nm),
        "reference": np.sort(rf),
    }
    if od is not None:
        d = Path(od)
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / f"seed_{seed}.npz", **s)
    log_structured_event(
        lg,
        "membership_splits_built",
        seed=seed,
        **{f"{k}_rows": len(v) for k, v in s.items()},
        **{f"{k}_frauds": int(y[v].sum()) for k, v in s.items()},
    )
    return s


def load_membership_splits(p: Path | str) -> dict[str, np.ndarray]:
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in SPLIT_NAMES}


def count_split_classes(df: pd.DataFrame, s: dict[str, np.ndarray]) -> dict[str, dict[str, int]]:
    y = df["Class"].to_numpy()
    return {
        k: {"normal": int((y[v] == 0).sum()), "fraud": int((y[v] == 1).sum())} for k, v in s.items()
    }


@dataclass(frozen=True)
class FittedFeatureScaler:
    mu: np.ndarray
    sd: np.ndarray

    def transform_features(self, df: pd.DataFrame) -> np.ndarray:
        x = apply_amount_log_transform(df)
        return ((x - self.mu) / self.sd).astype(np.float32)


def apply_amount_log_transform(df: pd.DataFrame) -> np.ndarray:
    x = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64, copy=True)
    x[:, -1] = np.log1p(x[:, -1])
    return x


def build_feature_scaler(train_df: pd.DataFrame) -> FittedFeatureScaler:
    x = apply_amount_log_transform(train_df)
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    log_structured_event(lg, "feature_scaler_fitted", rows=len(train_df))
    return FittedFeatureScaler(mu=mu, sd=sd)


def build_tensor_dataset(df: pd.DataFrame, sc: FittedFeatureScaler) -> TensorDataset:
    x = torch.from_numpy(sc.transform_features(df))
    y = torch.from_numpy(df["Class"].to_numpy(dtype=np.float32))
    return TensorDataset(x, y)


def make_torch_dataloaders(
    df: pd.DataFrame,
    s: dict[str, np.ndarray],
    bs: int = 256,
    seed: int = 0,
    eb: int = 4096,
) -> tuple[DataLoader, dict[str, DataLoader], FittedFeatureScaler]:
    sc = build_feature_scaler(df.iloc[s["members"]])
    g = torch.Generator().manual_seed(seed)
    tl = DataLoader(
        build_tensor_dataset(df.iloc[s["members"]], sc), batch_size=bs, shuffle=True, generator=g
    )
    el = {
        k: DataLoader(build_tensor_dataset(df.iloc[s[k]], sc), batch_size=eb, shuffle=False)
        for k in SPLIT_NAMES
    }
    return tl, el, sc

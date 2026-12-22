from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from privaud.data import EXPECTED_COLUMNS, V_COLUMNS


def make_synthetic_creditcard_frame(n: int = 240, nf: int = 40, seed: int = 7) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    y = np.zeros(n, dtype=np.int64)
    y[r.choice(n, size=nf, replace=False)] = 1
    v = r.normal(size=(n, len(V_COLUMNS))) + y[:, None] * 1.5
    df = pd.DataFrame(v, columns=V_COLUMNS)
    df.insert(0, "Time", np.sort(r.uniform(0, 172_800, size=n)))
    df["Amount"] = r.lognormal(3.0, 1.2, size=n).round(2)
    df["Class"] = y
    return df[EXPECTED_COLUMNS]


@pytest.fixture
def synthetic_frame() -> pd.DataFrame:
    return make_synthetic_creditcard_frame()


@pytest.fixture
def synthetic_csv(tmp_path: Path, synthetic_frame: pd.DataFrame) -> Path:
    p = tmp_path / "creditcard.csv"
    synthetic_frame.to_csv(p, index=False)
    return p


@pytest.fixture
def data_config(tmp_path: Path) -> Path:
    p = tmp_path / "data.yaml"
    p.write_text("path: creditcard.csv\nchecksum: null\nseeds: [0, 1, 2, 3, 4]\n", encoding="utf-8")
    return p

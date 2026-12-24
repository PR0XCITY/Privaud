import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from privaud.models import FraudMLP, load_fraud_mlp_safetensors

ASSETS = Path(__file__).resolve().parent / "assets"
ALLOWED_EPSILONS = ("inf", "5", "1", "0.5")
NUM_RECORDS = 200
RECORD_IDS = tuple(range(1, NUM_RECORDS + 1))
NUM_FEATURES = 30


class InvalidInputError(ValueError):
    pass


@dataclass(frozen=True)
class DemoAssets:
    models: dict[str, FraudMLP]
    features: np.ndarray
    is_fraud: np.ndarray
    is_member: np.ndarray
    scores: dict[str, np.ndarray]
    summary: dict[str, Any]


def validate_record_id(v: object) -> int:
    if type(v) is not int or v not in RECORD_IDS:
        raise InvalidInputError("record is not in the allowed set")
    return v


def validate_epsilon(v: object) -> str:
    if type(v) is not str or v not in ALLOWED_EPSILONS:
        raise InvalidInputError("epsilon is not in the allowed set")
    return v


def load_demo_assets(d: Path = ASSETS) -> DemoAssets:
    j = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    if tuple(j["epsilons"]) != ALLOWED_EPSILONS:
        raise ValueError("asset epsilons do not match the allowed set")
    with np.load(d / "records.npz", allow_pickle=False) as z:
        x, f, m, s = z["features"], z["is_fraud"], z["is_member"], z["rmia_scores"]
    if x.shape != (NUM_RECORDS, NUM_FEATURES) or s.shape != (len(ALLOWED_EPSILONS), NUM_RECORDS):
        raise ValueError("demo record arrays have unexpected shapes")
    if len(f) != NUM_RECORDS or len(m) != NUM_RECORDS or not np.isfinite(x).all():
        raise ValueError("demo record arrays are invalid")
    if not ((s >= 0) & (s <= 1)).all():
        raise ValueError("attack scores must lie in [0, 1]")
    return DemoAssets(
        models={
            e: load_fraud_mlp_safetensors(j["model"], d / "models" / f"eps_{e}.safetensors")
            for e in ALLOWED_EPSILONS
        },
        features=x,
        is_fraud=f,
        is_member=m,
        scores=dict(zip(ALLOWED_EPSILONS, s, strict=True)),
        summary=j,
    )


@torch.no_grad()
def compute_record_fraud_score(a: DemoAssets, r: int, e: str) -> float:
    i, k = validate_record_id(r) - 1, validate_epsilon(e)
    return float(torch.sigmoid(a.models[k](torch.from_numpy(a.features[i : i + 1]))).item())


def get_attack_confidence(a: DemoAssets, r: int, e: str) -> float:
    return float(a.scores[validate_epsilon(e)][validate_record_id(r) - 1])


def get_target_metric(a: DemoAssets, e: str, k: str) -> tuple[float, float]:
    v = a.summary["targets"][f"dp_eps_{validate_epsilon(e)}"][k]
    return float(v["mean"]), float(v["std"])


def format_record_label(a: DemoAssets, r: int) -> str:
    c = "fraud" if a.is_fraud[validate_record_id(r) - 1] else "normal"
    return f"Record {r} ({c})"


def format_epsilon_option(e: str) -> str:
    return "\u221e (no DP)" if validate_epsilon(e) == "inf" else e

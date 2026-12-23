import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from privaud.attacks.scores import (
    AttackOutput,
    compute_fraud_logit,
    stack_member_nonmember_labels,
)
from privaud.data import build_feature_scaler, make_torch_dataloaders
from privaud.dp import train_private_mlp
from privaud.logs import get_structured_logger, log_structured_event
from privaud.models import load_fraud_mlp_safetensors, save_model_state_safetensors
from privaud.train import train_nonprivate_mlp

lg = get_structured_logger("privaud.attacks.shadow")

CACHE_VERSION = 1


@dataclass
class FittedShadowAttack:
    classifiers: dict[int, Pipeline]
    cache_dir: Path
    trained_shadows: int
    loaded_shadows: int


def compute_shadow_config_hash(tc: dict[str, Any], sc: dict[str, Any]) -> str:
    k = {
        "v": CACHE_VERSION,
        "target": {a: b for a, b in tc.items() if a not in ("output_dir",)},
        "shadow_split": {
            "in_fraction": sc.get("in_fraction", 0.5),
            "validation_fraction": sc.get("validation_fraction", 0.1),
            "batch_size": sc.get("batch_size", 256),
        },
    }
    return hashlib.sha256(json.dumps(k, sort_keys=True).encode()).hexdigest()[:12]


def build_attack_feature_matrix(z: np.ndarray) -> np.ndarray:
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -700.0, 700.0)))
    return np.column_stack([1.0 - p, p, z])


def build_shadow_split(
    rf: np.ndarray, y: np.ndarray, sd: int, inf: float, vf: float
) -> dict[str, np.ndarray]:
    i, o = train_test_split(rf, train_size=inf, stratify=y[rf], random_state=sd)
    t, v = train_test_split(i, test_size=vf, stratify=y[i], random_state=sd + 1)
    e = np.array([], dtype=np.int64)
    return {
        "members": np.sort(t),
        "validation": np.sort(v),
        "nonmembers": np.sort(o),
        "reference": e,
    }


def derive_shadow_seed(s: int, k: int) -> int:
    return 1000 * (s + 1) + k


def train_or_load_shadow_model(
    tc: dict[str, Any],
    sc: dict[str, Any],
    df: pd.DataFrame,
    rf: np.ndarray,
    s: int,
    k: int,
    cd: Path,
) -> tuple[nn.Module, dict[str, np.ndarray], bool]:
    mp = cd / f"shadow_{k}.safetensors"
    ip = cd / f"shadow_{k}_split.npz"
    if mp.is_file() and ip.is_file():
        with np.load(ip, allow_pickle=False) as z:
            sp = {a: z[a] for a in z.files}
        log_structured_event(lg, "shadow_loaded_from_cache", seed=s, shadow=k, path=str(mp))
        return load_fraud_mlp_safetensors(tc, mp), sp, False
    sd = derive_shadow_seed(s, k)
    y = df["Class"].to_numpy()
    sp = build_shadow_split(
        rf, y, sd, float(sc.get("in_fraction", 0.5)), float(sc.get("validation_fraction", 0.1))
    )
    tl, el, _ = make_torch_dataloaders(df, sp, bs=int(sc.get("batch_size", 256)), seed=sd)
    ft = train_private_mlp if "epsilon" in tc else train_nonprivate_mlp
    o = ft({**tc, "output_dir": None}, (tl, el), sd)
    cd.mkdir(parents=True, exist_ok=True)
    save_model_state_safetensors(o.model, mp)
    np.savez(ip, **sp)
    log_structured_event(lg, "shadow_trained", seed=s, shadow=k, shadow_seed=sd, path=str(mp))
    return o.model, sp, True


def compute_shadow_in_out_features(
    m: nn.Module, df: pd.DataFrame, sp: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sc = build_feature_scaler(df.iloc[sp["members"]])
    ix = np.concatenate([sp["members"], sp["nonmembers"]])
    x = torch.from_numpy(sc.transform_features(df.iloc[ix]))
    z = compute_fraud_logit(m, x)
    im = np.concatenate(
        [np.ones(len(sp["members"]), dtype=bool), np.zeros(len(sp["nonmembers"]), dtype=bool)]
    )
    return build_attack_feature_matrix(z), im, df["Class"].to_numpy()[ix]


def subsample_rows_per_class(n: int, mx: int, r: np.random.Generator) -> np.ndarray:
    if n <= mx:
        return np.arange(n)
    return np.sort(r.choice(n, size=mx, replace=False))


def fit_shadow_attack(
    tc: dict[str, Any],
    sc: dict[str, Any],
    df: pd.DataFrame,
    splits: dict[str, np.ndarray],
    seed: int,
    cache_root: Path | str = Path("results/models/shadow"),
) -> FittedShadowAttack:
    h = compute_shadow_config_hash(tc, sc)
    cd = Path(cache_root) / f"{tc.get('name', 'target')}_{h}" / f"seed_{seed}"
    fs, ms, ys = [], [], []
    nt = 0
    K = int(sc.get("num_shadows", 4))
    for k in range(K):
        m, sp, tr = train_or_load_shadow_model(tc, sc, df, splits["reference"], seed, k, cd)
        nt += int(tr)
        f, im, y = compute_shadow_in_out_features(m, df, sp)
        fs.append(f)
        ms.append(im)
        ys.append(y)
    F, M, Y = np.concatenate(fs), np.concatenate(ms), np.concatenate(ys)
    r = np.random.default_rng(seed)
    cl: dict[int, Pipeline] = {}
    for c in (0, 1):
        w = np.flatnonzero(c == Y)
        w = w[subsample_rows_per_class(len(w), int(sc.get("max_attack_rows_per_class", 50000)), r)]
        p = make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=tuple(sc.get("attack_hidden", (32,))),
                max_iter=int(sc.get("attack_max_iter", 300)),
                early_stopping=True,
                random_state=seed,
            ),
        )
        p.fit(F[w], M[w])
        cl[c] = p
        log_structured_event(
            lg,
            "attack_classifier_fitted",
            seed=seed,
            true_class=c,
            rows=len(w),
            members=int(M[w].sum()),
        )
    return FittedShadowAttack(
        classifiers=cl, cache_dir=cd, trained_shadows=nt, loaded_shadows=K - nt
    )


def run_shadow_attack(
    target_model: nn.Module,
    members: tuple[torch.Tensor, torch.Tensor],
    nonmembers: tuple[torch.Tensor, torch.Tensor],
    attack: FittedShadowAttack,
) -> AttackOutput:
    x = torch.cat([members[0], nonmembers[0]])
    im, y = stack_member_nonmember_labels(members, nonmembers)
    f = build_attack_feature_matrix(compute_fraud_logit(target_model, x))
    s = np.zeros(len(y), dtype=np.float64)
    for c, p in attack.classifiers.items():
        w = y == c
        if w.any():
            s[w] = p.predict_proba(f[w])[:, 1]
    return AttackOutput(scores=s, is_member=im, y=y)

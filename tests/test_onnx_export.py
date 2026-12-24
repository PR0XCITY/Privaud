from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import pytest
import torch

from privaud.data import build_feature_scaler, build_membership_splits, make_torch_dataloaders
from privaud.models import FraudMLP
from privaud.onnx_export import ONNX_OPSET, RescaledModel, export_fraud_mlp_to_onnx
from privaud.train import train_nonprivate_mlp

TRAIN_CFG = {"name": "t", "hidden": [64, 32], "dropout": 0.0, "lr": 0.005, "epochs": 5}


@pytest.mark.parametrize("n", [1, 7, None])
def test_onnx_outputs_match_pytorch(
    tmp_path: Path, synthetic_frame: pd.DataFrame, n: int | None
) -> None:
    sp = build_membership_splits(synthetic_frame, 0, od=None)
    tl, el, _ = make_torch_dataloaders(synthetic_frame, sp, bs=32, seed=0)
    m = train_nonprivate_mlp(TRAIN_CFG, (tl, el), 0).model
    x = el["nonmembers"].dataset.tensors[0][:n]
    p = export_fraud_mlp_to_onnx(m, tmp_path / "m.onnx")
    s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    o = s.run(["logit"], {"features": x.numpy()})[0]
    with torch.no_grad():
        e = m(x).numpy()
    assert o.shape == e.shape
    np.testing.assert_allclose(o, e, atol=1e-5, rtol=0)


def test_onnx_model_is_valid_and_uses_expected_opset(tmp_path: Path) -> None:
    p = export_fraud_mlp_to_onnx(FraudMLP(), tmp_path / "m.onnx")
    m = onnx.load(str(p))
    onnx.checker.check_model(m)
    assert m.opset_import[0].version == ONNX_OPSET


def test_rescaled_model_accepts_target_scaled_features(synthetic_frame: pd.DataFrame) -> None:
    a = build_feature_scaler(synthetic_frame.iloc[:120])
    b = build_feature_scaler(synthetic_frame.iloc[120:])
    m = FraudMLP()
    x, z = [torch.from_numpy(s.transform_features(synthetic_frame)) for s in (a, b)]
    with torch.no_grad():
        np.testing.assert_allclose(RescaledModel(m, a, b)(x), m(z), atol=1e-4)

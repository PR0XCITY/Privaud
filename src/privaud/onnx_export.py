from pathlib import Path

import numpy as np
import torch
from torch import nn

from privaud.data import FittedFeatureScaler
from privaud.models import FraudMLP

ONNX_OPSET = 17


class RescaledModel(nn.Module):
    def __init__(self, m: FraudMLP, sf: FittedFeatureScaler, st: FittedFeatureScaler) -> None:
        super().__init__()
        self.model = m
        self.net = m.net
        self.register_buffer("scale", torch.from_numpy((sf.sd / st.sd).astype(np.float32)))
        self.register_buffer(
            "shift", torch.from_numpy(((sf.mu - st.mu) / st.sd).astype(np.float32))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x * self.scale + self.shift)


def export_fraud_mlp_to_onnx(m: FraudMLP | RescaledModel, p: Path | str) -> Path:
    q = Path(p)
    q.parent.mkdir(parents=True, exist_ok=True)
    m.eval()
    d = m.net[0].in_features
    torch.onnx.export(
        m,
        (torch.zeros(2, d),),
        str(q),
        input_names=["features"],
        output_names=["logit"],
        dynamic_axes={"features": {0: "batch"}, "logit": {0: "batch"}},
        opset_version=ONNX_OPSET,
        dynamo=False,
    )
    return q

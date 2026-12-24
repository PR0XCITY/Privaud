from pathlib import Path

import torch

from privaud.models import FraudMLP

ONNX_OPSET = 17


def export_fraud_mlp_to_onnx(m: FraudMLP, p: Path | str) -> Path:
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

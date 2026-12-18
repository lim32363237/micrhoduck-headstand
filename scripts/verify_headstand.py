"""Check the released v8 actor against CPU ONNX inference on demonstration starts."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch.nn import functional as F

from mjlab_microduck.publish.manifest import check_onnx, smoke_run_onnx, validate_manifest


def main():
    validate_manifest(json.loads(Path("manifest.json").read_text()))
    model = Path("policy.onnx")
    check_onnx(model)
    smoke_run_onnx(model)
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    with np.load("logs/diagnosis/demos/screened.npz") as data:
        x = torch.tensor(data["actor_obs"][:, 0].copy())
    x[:, 48:] = 0
    name = session.get_inputs()[0].name
    y = torch.tensor(np.concatenate([session.run(None, {name: r[None].numpy()})[0] for r in x]))
    actor = torch.load("logs/clone/tilt8/model_7.pt", map_location="cpu",
                       weights_only=True)["actor_state_dict"]
    x = (x - actor["obs_normalizer._mean"]) / (actor["obs_normalizer._std"] + 0.01)
    for k in (0, 2, 4, 6):
        x = F.linear(x, actor[f"mlp.{k}.weight"], actor[f"mlp.{k}.bias"])
        if k < 6:
            x = F.elu(x)
    torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-5)
    print(f"{len(y)} starts, max absolute error {(x-y).abs().max().item():.3g}")


if __name__ == "__main__":
    main()

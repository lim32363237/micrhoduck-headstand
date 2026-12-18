"""Scale the antisymmetric component of a headstand actor before action clipping."""
import argparse
from pathlib import Path

import torch

from mjlab_microduck.tasks.symmetry import microduck_vel_symmetry


def sweep(source: Path, out: Path, scales: list[float]) -> None:
    state = torch.load(source, map_location="cpu", weights_only=False)
    actor = state["actor_state_dict"]
    layer = torch.cat((actor["mlp.6.weight"], actor["mlp.6.bias"][:, None]), dim=1)
    _, pair = microduck_vel_symmetry(None, None, layer.T)
    symmetric = pair.view(2, -1, 14).mean(0).T
    out.mkdir(parents=True, exist_ok=False)
    for scale in scales:
        adjusted = torch.lerp(symmetric, layer, scale)
        actor["mlp.6.weight"] = adjusted[:, :-1].contiguous()
        actor["mlp.6.bias"] = adjusted[:, -1].contiguous()
        state["infos"]["asymmetry_scale"] = scale
        torch.save(state, out / f"scale_{scale:g}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("scales", nargs="+", type=float)
    args = parser.parse_args()
    sweep(args.source, args.out, args.scales)

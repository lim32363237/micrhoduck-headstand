"""Reset an rsl_rl checkpoint's exploration std without changing policy means."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--std", type=float, default=0.3)
    args = parser.parse_args()

    checkpoint = torch.load(args.source, map_location="cpu", weights_only=False)
    std = checkpoint["actor_state_dict"]["distribution.std_param"]
    std.fill_(args.std)

    # PPO's first optimizer parameter is distribution.std_param in rsl_rl 5.x.
    state = checkpoint["optimizer_state_dict"]["state"][0]
    state["exp_avg"].zero_()
    state["exp_avg_sq"].zero_()
    state["step"].zero_()

    checkpoint.setdefault("infos", {})["std_reset"] = {
        "source": str(args.source.resolve()),
        "std": args.std,
    }
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.destination)
    print(args.destination)
    print(f"std={std.tolist()}")


if __name__ == "__main__":
    main()

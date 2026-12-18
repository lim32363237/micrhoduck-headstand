"""Fit standalone HOME-relative actors on screened trajectories, split by episode."""

import argparse
from pathlib import Path

import numpy as np
import torch
from rsl_rl.modules.normalization import EmpiricalNormalization
from torch import nn


def train(args):
    torch.manual_seed(args.seed)
    device = args.device
    demo = np.load(args.data)
    x = torch.as_tensor(demo["actor_obs"], device=device)
    y = torch.as_tensor(demo["frames"][:, :, 41:55], device=device)
    if (
        x.ndim != 3
        or x.shape[1] < 5
        or x.shape[2] != 61
        or y.shape != (*x.shape[:2], 14)
        or len(x) < 60
    ):
        raise ValueError("Expected 61D observations and 14D post-clipping commands")
    if (
        not torch.isfinite(x).all()
        or not torch.isfinite(y).all()
        or y.abs().max() > 1.0
    ):
        raise ValueError("Expected finite observations and clipped actions")
    torch.testing.assert_close(x[1:, :, 34:48], y[:-1], rtol=0, atol=0)
    episodes = torch.randperm(x.shape[1], device=device)
    holdout, train_ids = episodes[: len(episodes) // 5], episodes[len(episodes) // 5 :]
    args.out.mkdir(exist_ok=True, parents=True)
    for method in args.methods:
        state = torch.load(args.entry, map_location=device, weights_only=False)
        actor = state["actor_state_dict"]
        norm = EmpiricalNormalization(61).to(device)
        mlp = nn.Sequential(
            nn.Linear(61, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 14),
        ).to(device)
        if method.startswith("warm"):
            mlp.load_state_dict(
                {k[4:]: v for k, v in actor.items() if k.startswith("mlp.")}
            )
            norm.load_state_dict(
                {
                    k.removeprefix("obs_normalizer."): v
                    for k, v in actor.items()
                    if k.startswith("obs_normalizer.")
                }
            )
        else:
            norm.update(x[:, train_ids].reshape(-1, 61))
        norm.eval()
        inputs = norm(x)
        opt = torch.optim.AdamW(mlp.parameters(), lr=0.0004)
        for step in range(1, max(args.steps) + 1):
            # Half of each batch comes from entry, the rest covers balance.
            i = train_ids[torch.randint(len(train_ids), (512,), device=device)]
            t = torch.randint(len(x), (512,), device=device)
            t[:256] = torch.randint(55, (256,), device=device)
            batch = inputs[t, i]
            if method.endswith("noise"):
                batch = batch + 0.04 * torch.randn_like(batch)
            pred = mlp(batch)
            loss = (pred - y[t, i]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step in args.steps:
                with torch.no_grad():
                    err = (
                        mlp(inputs[:, holdout]).clamp(-1, 1) - y[:, holdout]
                    ).square()
                    print(
                        method,
                        step,
                        "heldout RMSE entry/hold",
                        float(err[:55].mean().sqrt()),
                        float(err[55:].mean().sqrt()),
                        flush=True,
                    )
                actor.update({"mlp." + k: v for k, v in mlp.state_dict().items()})
                actor.update(
                    {"obs_normalizer." + k: v for k, v in norm.state_dict().items()}
                )
                actor["distribution.std_param"].fill_(0.05)
                state["iter"] = 0
                state["optimizer_state_dict"]["state"].clear()
                state["infos"] = {
                    "common_step_counter": 0,
                    "bc_source": str(args.data),
                    "method": method,
                    "steps": step,
                    "seed": args.seed,
                }
                torch.save(state, args.out / f"{method}_{step}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    parser.add_argument(
        "--data", type=Path, default=Path("logs/diagnosis/demos/screened.npz")
    )
    parser.add_argument("--out", type=Path, default=Path("logs/clone"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=81)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["scratch", "warm", "scratch_noise", "warm_noise"],
        default=["scratch", "warm", "scratch_noise", "warm_noise"],
    )
    parser.add_argument("--steps", nargs="+", type=int, default=[500, 2000, 5000])
    train(parser.parse_args())

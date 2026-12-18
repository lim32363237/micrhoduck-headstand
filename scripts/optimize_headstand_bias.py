"""Search symmetric output offsets and optional gains on randomized standing starts."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from probe_headstand_handoff import TASK, _load_frozen_actor

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.symmetry import microduck_vel_symmetry


@torch.no_grad()
def tilt_projection(encoder, path, device, axis="roll"):
    """Fit a linear readout of inverted tilt from frozen penultimate features."""
    with np.load(path) as archive:
        trajectories = torch.as_tensor(archive["actor_obs"], device=device)
        obs = trajectories.flatten(0, 1)
    features = encoder(obs)
    design = torch.cat((features, torch.ones_like(features[:, :1])), dim=1)
    # Projected gravity is positive along body z when inverted.
    if axis == "pitch":
        # Stable headstands retain a forward lean. Center on the final second.
        error = obs[:, 3] - trajectories[-50:, :, 3].median()
    elif axis == "roll_rate":
        # d(gravity_y)/dt = (gravity x angular_velocity)_y in the body frame.
        # Scale to the approximate change over four 20 ms control frames.
        error = 0.08 * (obs[:, 5] * obs[:, 0] - obs[:, 3] * obs[:, 2])
    else:
        error = obs[:, 4]
    target = error * obs[:, 5].clamp(0, 1)
    ridge = torch.eye(design.shape[1], device=device)
    return torch.linalg.solve(design.T @ design + ridge, design.T @ target)


def search(args):
    cfg = load_env_cfg(TASK)
    cfg.seed = args.seed
    cfg.curriculum.clear()
    cfg.auto_reset = False
    count, repeats = args.population, args.repeats
    n = cfg.scene.num_envs = count * repeats
    cfg.events["reset_stand_to_headstand"].params.update(
        standing_prob=1.0,
        target_prob=0.0,
        transition_prob=0.0,
        transition_omega_range=(0.0, 0.0),
    )
    agent = load_rl_cfg(TASK)
    base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(base, clip_actions=agent.clip_actions)
    runner = load_runner_cls(TASK)(env, asdict(agent), log_dir=None, device=base.device)
    actor = _load_frozen_actor(runner.alg.actor, args.source, base.device)
    state = torch.load(args.source, map_location="cpu", weights_only=False)
    weight = state["actor_state_dict"]["mlp.6.weight"].clone()
    bias = state["actor_state_dict"]["mlp.6.bias"].clone()
    head = SceneEntityCfg("robot", body_names=("jaw_soft",))
    head.resolve(base.scene)
    args.out.mkdir(parents=True, exist_ok=False)
    width = 28 if args.gains else 14
    mean = torch.zeros(width, device=base.device)
    std = torch.full_like(mean, 0.055)
    if args.gains:
        std[:14] = 0.03
        std[14:] = 0.045
    if args.lateral:
        std.fill_(0.09)
        layer = torch.cat((weight, bias[:, None]), dim=1).to(base.device)
        _, pair = microduck_vel_symmetry(base, None, layer.T)
        asymmetric = layer - pair.view(2, -1, 14).mean(0).T
    if args.tilt:
        encoder = torch.nn.Sequential(actor.obs_normalizer, *list(actor.mlp)[:-1])
        projection = tilt_projection(encoder, args.tilt, base.device, args.axis)
        std.fill_(0.25)
    idle_slots = slice(None, None, 1 if args.zero_commands else 2)
    for gen in range(args.generations):
        obs, _ = env.reset()
        noise = torch.randn(count, width, device=base.device) * std
        _, pair = microduck_vel_symmetry(base, None, noise[:, :14])
        mirrored = pair[count:]
        if args.tilt and args.axis in ("roll", "roll_rate"):
            mirrored = -mirrored
        if args.lateral:
            _, signs = microduck_vel_symmetry(base, None, torch.ones_like(noise))
            mirrored = mirrored * signs[count:]
        if args.gains:
            # The multiplier of a mirrored action has even parity.
            _, gains = microduck_vel_symmetry(base, None, noise[:, 14:])
            _, signs = microduck_vel_symmetry(
                base, None, torch.ones_like(noise[:, 14:])
            )
            mirrored = torch.cat((mirrored, gains[count:] * signs[count:]), dim=1)
        bound = 0.75 if args.tilt else 0.15
        candidates = (mean + 0.5 * (noise + mirrored)).clamp(-bound, bound)
        candidates[0] = 0
        candidates[1] = mean
        offsets = candidates.repeat_interleave(repeats, 0)
        scale = 1 + offsets[:, 14:] if args.gains else 1.0
        streak = torch.zeros(n, device=base.device)
        longest = torch.zeros_like(streak)
        lateral = torch.zeros_like(streak)
        peak = torch.zeros_like(streak)
        for step in range(180):
            obs["actor"][idle_slots, 48:] = 0
            with torch.no_grad():
                if args.tilt:
                    hidden = encoder(obs["actor"])
                    if gen == step == 0:
                        torch.testing.assert_close(actor.mlp[-1](hidden), actor(obs))
                    tilt = hidden @ projection[:-1] + projection[-1]
                    raw = actor.mlp[-1](hidden) + tilt[:, None] * offsets
                else:
                    raw = actor(obs)
                if args.tilt:
                    action = raw
                elif args.lateral:
                    _, pair = microduck_vel_symmetry(base, None, raw)
                    action = raw + 0.5 * offsets * (raw - pair[n:])
                else:
                    action = raw * scale + offsets[:, :14]
                action = action.clamp(-1, 1)
            obs, _, done, _ = env.step(action)
            base.scene.update(dt=0.0)
            if done.any():
                raise RuntimeError("unexpected early termination")
            strict = mdp.strict_headstand_mask(base, head)
            streak = (streak + 1) * strict
            longest = torch.maximum(longest, streak)
            lateral = torch.maximum(
                lateral,
                mdp._lateral_axis_z(base.scene["robot"].data.root_link_quat_w).abs(),
            )
            load = base.scene.sensors["headstand_top_contact"].data.force
            peak = torch.maximum(peak, load.norm(dim=-1).flatten(1).amax(1))
        if not torch.isfinite(peak + lateral).all():
            raise ValueError("Nonfinite rollout")
        good = (longest >= 100) & (lateral <= 0.5)
        score = (
            (good.float() + 0.25 * (longest / 100).clamp(max=1) * (lateral <= 0.5))
            .view(count, repeats)
            .mean(1)
        )
        # Penalize the upper tail of sampled peak loads across randomized starts.
        if args.peak_weight:
            tail = peak.view(count, repeats).topk(max(1, repeats // 10)).values
            score -= args.peak_weight * tail.mean(1)
        elite = candidates[score.topk(count // 6).indices]
        mean = elite.mean(0)
        std = (
            elite.std(0).clamp(0.035, 0.25)
            if args.tilt
            else elite.std(0).clamp(0.012, 0.06)
        )
        if args.tilt:
            delta = torch.outer(mean, projection).cpu()
            state["actor_state_dict"]["mlp.6.weight"] = weight + delta[:, :-1]
            state["actor_state_dict"]["mlp.6.bias"] = bias + delta[:, -1]
            state["infos"]["tilt_search"] = {
                "axis": args.axis,
                "seed": args.seed,
                "generation": gen,
                "gains": mean.tolist(),
                "source": str(args.source),
            }
        elif args.lateral:
            adjusted = (layer + mean[:, None] * asymmetric).cpu()
            state["actor_state_dict"]["mlp.6.weight"] = adjusted[:, :-1].contiguous()
            state["actor_state_dict"]["mlp.6.bias"] = adjusted[:, -1].contiguous()
            state["infos"]["lateral_search"] = {
                "scale": (1 + mean).tolist(),
                "seed": args.seed,
                "generation": gen,
                "source": str(args.source),
            }
        else:
            gain = 1 + mean[14:].cpu() if args.gains else torch.ones_like(bias)
            state["actor_state_dict"]["mlp.6.weight"] = weight * gain[:, None]
            state["actor_state_dict"]["mlp.6.bias"] = bias * gain + mean[:14].cpu()
            state["infos"]["bias_search"] = {
                "seed": args.seed,
                "generation": gen,
                "peak_weight": args.peak_weight,
                "delta": mean[:14].tolist(),
                "gain": gain.tolist(),
                "source": str(args.source),
            }
        state["infos"]["zero_commands"] = args.zero_commands
        torch.save(state, args.out / f"model_{gen}.pt")
        rates = good.float().view(count, repeats).mean(1)
        print(
            gen,
            "base,previous mean,best",
            float(rates[0]),
            float(rates[1]),
            float(rates.max()),
            "peak_N",
            float(peak.max()),
            flush=True,
        )
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--population", type=int, default=64)
    p.add_argument("--repeats", type=int, default=64)
    p.add_argument("--generations", type=int, default=8)
    p.add_argument("--seed", type=int, default=1122)
    p.add_argument(
        "--gains",
        action="store_true",
        help="Also optimize symmetric output gains before clipping",
    )
    p.add_argument(
        "--peak-weight",
        type=float,
        default=0.0,
        help="Score cost per N of mean worst-decile shell peak",
    )
    p.add_argument(
        "--lateral",
        action="store_true",
        help="Optimize per-joint antisymmetric component scales",
    )
    p.add_argument(
        "--tilt", type=Path, help="Screened demonstrations for late tilt feedback"
    )
    p.add_argument("--axis", choices=("roll", "pitch", "roll_rate"), default="roll")
    p.add_argument(
        "--zero-commands",
        action="store_true",
        help="Evaluate every candidate with idle commands only",
    )
    args = p.parse_args()
    if args.axis != "roll" and not args.tilt:
        p.error("--axis requires --tilt")
    if sum((args.lateral, args.gains, bool(args.tilt))) > 1:
        p.error("Choose one of --lateral, --tilt and --gains")
    search(args)

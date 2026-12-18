"""Evaluate standalone actors without expert actions, timers or reset curricula."""

import argparse
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from probe_headstand_handoff import TASK, _load_frozen_actor

from mjlab_microduck.tasks import mdp


def evaluate(args):
    cfg = load_env_cfg(TASK)
    cfg.curriculum.clear()
    cfg.auto_reset = False
    cfg.seed = args.seed
    size = args.num_envs
    n = cfg.scene.num_envs = size * len(args.models)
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
    actors = [
        _load_frozen_actor(runner.alg.actor, path, base.device) for path in args.models
    ]
    head = SceneEntityCfg("robot", body_names=("jaw_soft",))
    head.resolve(base.scene)
    robot = base.scene["robot"]
    obs, _ = env.reset()
    frames = []
    first = torch.full((n,), 1000, device=base.device)
    longest = torch.zeros(n, device=base.device)
    streak = torch.zeros_like(longest)
    if not 100 <= args.steps <= base.max_episode_length:
        raise ValueError("Evaluation needs at least 2 s and must fit in one episode")
    for t in range(args.steps):
        if args.zero_commands:
            obs["actor"][:, 48:] = 0
        with torch.no_grad():
            action = torch.cat(
                [
                    actor(obs[j * size : (j + 1) * size])
                    for j, actor in enumerate(actors)
                ]
            ).clamp(-1, 1)
        obs, _, done, _ = env.step(action)
        base.scene.update(dt=0.0)
        support, inv, align, speed = mdp._headstand_state(base, head)
        strict = mdp.strict_headstand_mask(base, head)
        first = torch.where(support & (first == 1000), t + 1, first)
        streak = (streak + 1) * strict
        longest = torch.maximum(longest, streak)
        q = base.sim.data.qpos.clone()
        q[:, :3] -= base.scene.env_origins
        feet = base.scene.sensors["feet_ground_contact"].data.force
        top = base.scene.sensors["headstand_top_contact"].data.force
        frames.append(
            torch.cat(
                [
                    q,
                    base.sim.data.qvel.clone(),
                    action,
                    robot.data.actuator_force.clone(),
                    feet.reshape(n, -1),
                    top.reshape(n, -1),
                    torch.stack([support, inv, align, speed, strict], 1),
                ],
                1,
            )
        )
        if done.any() and t + 1 < base.max_episode_length:
            raise RuntimeError("early termination")
    f = torch.stack(frames)
    if not torch.isfinite(f).all():
        raise ValueError("nonfinite rollout")
    w, x, y, z = f[:, :, 3:7].unbind(-1)
    flat = (2 * (w * x + y * z)).abs().amax(0) <= 0.5
    aligned = (
        (f[:, :, 78] > 0)
        & (f[:, :, 79] >= np.cos(np.deg2rad(35)))
        & (f[:, :, 80] >= np.cos(np.deg2rad(30)))
    ).any(0)
    peak = f[:, :, 75:78].norm(dim=2).amax(0)
    print("seed", args.seed, "trials per model", size, "steps", args.steps)
    for j, path in enumerate(args.models):
        sl = slice(j * size, (j + 1) * size)
        metrics = {
            "top": first < 1000,
            "aligned": aligned,
            "strict": longest > 0,
            "half": longest >= 25,
            "two": longest >= 100,
            "flat_two": flat & (longest >= 100),
            "final_two": flat & (streak >= 100),
        }
        print(
            path,
            *(f"{name}={int(value[sl].sum())}" for name, value in metrics.items()),
            "best_steps",
            int(longest[sl].max()),
            "peak_p90_N",
            round(float(peak[sl].quantile(0.9)), 2),
            "peak_tail_N",
            round(float(peak[sl].topk(max(1, size // 10)).values.mean()), 2),
            "peak_N",
            round(float(peak[sl].max()), 1),
            flush=True,
        )
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        mujoco.mj_saveModel(base.sim.mj_model, str(args.out / "model.mjb"), None)
        np.savez_compressed(
            args.out / "run0.npz",
            frames=f.cpu().numpy(),
            first=first.cpu().numpy(),
            longest=longest.cpu().numpy(),
            flat=flat.cpu().numpy(),
            models=[str(p) for p in args.models],
            seed=args.seed,
            zero_commands=args.zero_commands,
            lag=robot.actuators[0]._delay_buffer.current_lags.cpu().numpy(),
        )
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--seed", type=int, default=735)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--zero-commands",
        action="store_true",
        help="Force all 13 actor command slots to deployment idle",
    )
    evaluate(parser.parse_args())

"""Evaluate a checkpoint only from normal two-foot standing resets.

Example:
  uv run scripts/eval_stand_to_headstand.py path/to/model_1499.pt --num-envs 256
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from mjlab_microduck.tasks import mdp

TASK = "Mjlab-StandToHeadstand-Flat-MicroDuck"


def evaluate(checkpoint: Path, num_envs: int, seed: int) -> None:
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = num_envs
    cfg.curriculum.clear()
    reset = cfg.events["reset_stand_to_headstand"].params
    reset.update(
        standing_prob=1.0,
        transition_prob=0.0,
        target_prob=0.0,
        tilt_noise_deg=2.0,
        joint_noise=0.03,
        height_noise=0.001,
        transition_omega_range=(0.0, 0.0),
    )

    cfg.seed = seed
    agent_cfg = load_rl_cfg(TASK)
    base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(TASK)
    if runner_cls is None:
        raise RuntimeError(f"No runner registered for {TASK}")
    runner = runner_cls(env, asdict(agent_cfg), log_dir=None, device="cuda:0")
    runner.load(
        str(checkpoint),
        load_cfg={
            "actor": True,
            "critic": False,
            "optimizer": False,
            "iteration": False,
            "rnd": False,
        },
        map_location="cuda:0",
    )
    policy = runner.get_inference_policy(device="cuda:0")
    head_cfg = SceneEntityCfg("robot", body_names=("jaw_soft",))
    head_cfg.resolve(base.scene)

    try:
        obs, _ = env.reset()
        streak = torch.zeros(num_envs, device=base.device)
        longest = torch.zeros_like(streak)
        first_strict = torch.full_like(streak, float("nan"))
        first_top = torch.full_like(streak, float("nan"))
        top_only_steps = torch.zeros_like(streak)
        progress = torch.zeros_like(streak)
        max_inverted = torch.full_like(streak, -1.0)
        min_top_only_speed = torch.full_like(streak, float("inf"))
        finite = torch.ones(num_envs, dtype=torch.bool, device=base.device)

        for step in range(base.max_episode_length):
            with torch.inference_mode():
                actions = policy(obs)
            obs, reward, dones, _ = env.step(actions)
            base.scene.update(dt=0.0)  # Refresh final-frame contact sensor caches.

            top = mdp._sensor_any_contact(base, "headstand_top_contact")
            other = mdp._sensor_any_contact(base, "headstand_other_contact")
            top_only = top & ~other
            first_top = torch.where(
                torch.isnan(first_top) & top_only,
                first_top.new_full(first_top.shape, (step + 1) * base.step_dt),
                first_top,
            )
            top_only_steps += top_only.float()

            supported, inverted, _, speed = mdp._headstand_state(base, head_cfg)
            del supported
            progress = torch.maximum(
                progress, (base._sth_max / np.pi).clamp(0.0, 1.0)
            )
            max_inverted = torch.maximum(max_inverted, inverted)
            min_top_only_speed = torch.minimum(
                min_top_only_speed,
                torch.where(
                    top_only, speed, torch.full_like(speed, float("inf"))
                ),
            )
            holding = mdp.strict_headstand_mask(base, head_cfg)
            first_strict = torch.where(
                torch.isnan(first_strict) & holding,
                first_strict.new_full(first_strict.shape, (step + 1) * base.step_dt),
                first_strict,
            )
            streak = torch.where(holding, streak + base.step_dt, 0.0)
            longest = torch.maximum(longest, streak)
            finite &= torch.isfinite(obs["actor"]).all(dim=1) & torch.isfinite(reward)
            if dones.any() and step + 1 < base.max_episode_length:
                raise RuntimeError("Unexpected early termination during standing-only evaluation")

        success = (progress >= 160.0 / 180.0) & (longest >= 2.0)
        first_top_filled = torch.nan_to_num(first_top, nan=cfg.episode_length_s)
        first_strict_filled = torch.nan_to_num(first_strict, nan=cfg.episode_length_s)

        print(f"checkpoint={checkpoint}")
        print(f"episodes={num_envs} finite={finite.sum().item()}/{num_envs}")
        print(
            f"success={success.sum().item()}/{num_envs} "
            f"({100.0 * success.float().mean().item():.2f}%)"
        )
        print(
            "progress_fraction "
            f"mean={progress.mean().item():.4f} "
            f"p50={torch.quantile(progress, 0.5).item():.4f} "
            f"p90={torch.quantile(progress, 0.9).item():.4f} "
            f"max={progress.max().item():.4f}"
        )
        print(
            "longest_hold_s "
            f"mean={longest.mean().item():.4f} "
            f"p50={torch.quantile(longest, 0.5).item():.4f} "
            f"p90={torch.quantile(longest, 0.9).item():.4f} "
            f"max={longest.max().item():.4f}"
        )
        print(
            f"reached_top_only={(~torch.isnan(first_top)).sum().item()}/{num_envs} "
            f"first_top_s_p50={torch.quantile(first_top_filled, 0.5).item():.4f} "
            f"first_strict_s_p50={torch.quantile(first_strict_filled, 0.5).item():.4f} "
            f"top_only_fraction_mean={(top_only_steps / base.max_episode_length).mean().item():.4f}"
        )
        print(
            "gate_diagnostics "
            f"max_inverted_mean={max_inverted.mean().item():.4f} "
            f"max_inverted_p90={torch.quantile(max_inverted, 0.9).item():.4f} "
            f"min_top_only_speed_p50="
            f"{torch.quantile(min_top_only_speed.nan_to_num(posinf=99.0), 0.5).item():.4f}"
        )
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    evaluate(args.checkpoint.resolve(), args.num_envs, args.seed)


if __name__ == "__main__":
    main()

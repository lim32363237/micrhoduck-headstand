"""Evaluate recovery checkpoints on replay-only or target-only resets.

Examples:
  uv run scripts/eval_headstand_recovery.py model.pt --bucket replay --num-envs 256
  uv run scripts/eval_headstand_recovery.py model.pt --bucket target --num-envs 256
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from mjlab_microduck.tasks import mdp

TASK = "Mjlab-HeadstandRecovery-Flat-MicroDuck"


def evaluate(
    checkpoint: Path,
    bucket: Literal["replay", "target"],
    num_envs: int,
    seed: int,
    trace_output: Path | None = None,
    trace_env: int = 0,
    max_steps: int | None = None,
    delay_history: Literal["replay", "hold_last"] = "replay",
    velocity_scale: float | None = None,
) -> None:
    if trace_output is not None and not 0 <= trace_env < num_envs:
        raise ValueError(f"--trace-env must be in [0, {num_envs})")
    if max_steps is not None and max_steps <= 0:
        raise ValueError("--max-steps must be positive")
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.auto_reset = False
    cfg.curriculum.clear()
    replay = cfg.events["reset_stand_to_headstand_replay"].params
    replay["replay_prob"] = 1.0 if bucket == "replay" else 0.0

    if velocity_scale is not None:
        if bucket != "replay" or not 0 < velocity_scale <= 1:
            raise ValueError("Velocity override requires replay and a scale in (0, 1]")
        replay["velocity_scale"] = velocity_scale
    print(f"reset_parameters={replay}")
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

    strict_streak = torch.zeros(num_envs, device=base.device)
    longest_strict = torch.zeros_like(strict_streak)
    top_streak = torch.zeros_like(strict_streak)
    longest_top = torch.zeros_like(strict_streak)
    ever_top = torch.zeros(num_envs, dtype=torch.bool, device=base.device)
    max_top_inverted = torch.full_like(strict_streak, -1.0)
    max_top_head_down = torch.full_like(strict_streak, -1.0)
    min_top_speed = torch.full_like(strict_streak, float("inf"))
    finite = torch.ones(num_envs, dtype=torch.bool, device=base.device)
    trace: dict[str, list] | None = (
        {
            "time_s": [],
            "qpos": [],
            "qvel": [],
            "action": [],
            "actor_obs": [],
            "reward": [],
            "supported": [],
            "inverted": [],
            "head_down": [],
            "speed": [],
            "strict": [],
            "top_contact": [],
            "other_contact": [],
        }
        if trace_output is not None
        else None
    )

    try:
        obs, _ = env.reset()
        # reset()/step() call sim.sense() after their final forward pass, but a
        # ContactSensor cache may still hold data read before that pass (for
        # example by the reward manager).  Invalidate the scene sensor caches so
        # every gate below labels the same final qpos/qvel frame it diagnoses.
        base.scene.update(dt=0.0)
        if delay_history == "hold_last" and bucket == "replay":
            actuator = base.scene["robot"].actuators[0]
            delay_buffer = actuator._delay_buffer._buffer
            latest = delay_buffer._buffer[delay_buffer._pointer].clone()
            delay_buffer._buffer[:] = latest.unsqueeze(0)
        actual_replay = base._sth_spawn_replay.clone()
        expected = torch.ones_like(actual_replay) if bucket == "replay" else torch.zeros_like(actual_replay)
        if not torch.equal(actual_replay, expected):
            raise RuntimeError(
                f"Forced {bucket} reset produced {int(actual_replay.sum())}/{num_envs} replay rows"
            )
        start_supported, start_inverted, start_head_down, start_speed = (
            mdp._headstand_state(base, head_cfg)
        )
        start_top = mdp._sensor_any_contact(base, "headstand_top_contact")
        start_other = mdp._sensor_any_contact(base, "headstand_other_contact")
        start_strict = mdp.strict_headstand_mask(base, head_cfg)
        print(
            f"reset_state bucket={bucket} "
            f"top={int(start_top.sum())}/{num_envs} "
            f"other={int(start_other.sum())}/{num_envs} "
            f"supported={int(start_supported.sum())}/{num_envs} "
            f"strict={int(start_strict.sum())}/{num_envs} "
            f"head_down_p50={torch.quantile(start_head_down, 0.5).item():.3f} "
            f"speed_p50={torch.quantile(start_speed, 0.5).item():.3f}"
        )
        if trace is not None:
            trace["time_s"].append(0.0)
            for name, value in (
                ("qpos", base.sim.data.qpos),
                ("qvel", base.sim.data.qvel),
                ("action", torch.zeros_like(base.action_manager.action)),
                ("actor_obs", obs["actor"]),
                ("reward", torch.zeros(num_envs, device=base.device)),
                ("supported", start_supported),
                ("inverted", start_inverted),
                ("head_down", start_head_down),
                ("speed", start_speed),
                ("strict", start_strict),
            ):
                trace[name].append(
                    value[trace_env].detach().cpu().numpy().copy()
                )
            trace["top_contact"].append(start_top[trace_env].item())
            trace["other_contact"].append(start_other[trace_env].item())

        steps = min(base.max_episode_length, max_steps or base.max_episode_length)
        for step in range(steps):
            with torch.inference_mode():
                actions = policy(obs)
            obs, reward, dones, _ = env.step(actions)
            # Reward/termination code can populate contact sensor caches before
            # env.step()'s final forward/sense. Refresh before pairing contact
            # gates with the returned state.
            base.scene.update(dt=0.0)

            supported, inverted, head_down, speed = mdp._headstand_state(
                base, head_cfg
            )
            ever_top |= supported
            top_streak = torch.where(
                supported, top_streak + base.step_dt, 0.0
            )
            longest_top = torch.maximum(longest_top, top_streak)
            max_top_inverted = torch.maximum(
                max_top_inverted,
                torch.where(
                    supported,
                    inverted,
                    torch.full_like(inverted, -1.0),
                ),
            )
            max_top_head_down = torch.maximum(
                max_top_head_down,
                torch.where(
                    supported,
                    head_down,
                    torch.full_like(head_down, -1.0),
                ),
            )
            min_top_speed = torch.minimum(
                min_top_speed,
                torch.where(
                    supported,
                    speed,
                    torch.full_like(speed, float("inf")),
                ),
            )

            holding = mdp.strict_headstand_mask(base, head_cfg)
            strict_streak = torch.where(
                holding, strict_streak + base.step_dt, 0.0
            )
            longest_strict = torch.maximum(longest_strict, strict_streak)
            if trace is not None:
                trace["time_s"].append((step + 1) * base.step_dt)
                for name, value in (
                    ("qpos", base.sim.data.qpos),
                    ("qvel", base.sim.data.qvel),
                    ("action", actions),
                    ("actor_obs", obs["actor"]),
                    ("reward", reward),
                    ("supported", supported),
                    ("inverted", inverted),
                    ("head_down", head_down),
                    ("speed", speed),
                    ("strict", holding),
                ):
                    trace[name].append(
                        value[trace_env].detach().cpu().numpy().copy()
                    )
                trace["top_contact"].append(
                    mdp._sensor_any_contact(base, "headstand_top_contact")[
                        trace_env
                    ].item()
                )
                trace["other_contact"].append(
                    mdp._sensor_any_contact(base, "headstand_other_contact")[
                        trace_env
                    ].item()
                )
            finite &= (
                torch.isfinite(obs["actor"]).all(dim=1)
                & torch.isfinite(reward)
                & torch.isfinite(actions).all(dim=1)
            )

            if step + 1 < base.max_episode_length and dones.any():
                raise RuntimeError(
                    f"Unexpected early termination in {int(dones.sum())} {bucket} environments"
                )

        if trace is not None:
            trace_output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                trace_output,
                **{name: np.asarray(values) for name, values in trace.items()},
            )
            print(f"trace={trace_output} env={trace_env}")

        success_05 = longest_strict >= 0.5
        success_2 = longest_strict >= 2.0
        speed_filled = min_top_speed.nan_to_num(posinf=99.0)
        print(f"checkpoint={checkpoint}")
        print(
            f"bucket={bucket} episodes={num_envs} steps={steps} "
            f"finite={int(finite.sum())}/{num_envs}"
        )
        print(
            f"strict_success_0.5s={int(success_05.sum())}/{num_envs} "
            f"({100.0 * success_05.float().mean().item():.2f}%) "
            f"strict_success_2s={int(success_2.sum())}/{num_envs} "
            f"({100.0 * success_2.float().mean().item():.2f}%)"
        )
        print(
            "longest_strict_s "
            f"mean={longest_strict.mean().item():.4f} "
            f"p50={torch.quantile(longest_strict, 0.5).item():.4f} "
            f"p90={torch.quantile(longest_strict, 0.9).item():.4f} "
            f"max={longest_strict.max().item():.4f}"
        )
        print(
            f"ever_top_only={int(ever_top.sum())}/{num_envs} "
            f"top_streak_s_p50={torch.quantile(longest_top, 0.5).item():.4f} "
            f"top_streak_s_p90={torch.quantile(longest_top, 0.9).item():.4f}"
        )
        print(
            "gate_diagnostics "
            f"max_top_inverted_mean={max_top_inverted.mean().item():.4f} "
            f"max_top_head_down_mean={max_top_head_down.mean().item():.4f} "
            f"min_top_speed_p50={torch.quantile(speed_filled, 0.5).item():.4f} "
            f"min_top_speed_p90={torch.quantile(speed_filled, 0.9).item():.4f}"
        )
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--bucket", choices=("replay", "target"), required=True)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--trace-output",
        type=Path,
        help="Save per-step state, action, contact, and headstand metrics for one environment.",
    )
    parser.add_argument("--trace-env", type=int, default=0)
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Stop after this many control steps; useful for short reset diagnostics.",
    )
    parser.add_argument(
        "--delay-history",
        choices=("replay", "hold_last"),
        default="replay",
        help="Use captured delay history or hold its newest command across the queue.",
    )
    parser.add_argument("--velocity-scale", type=float, help="Scale qvel on the same first-stage rows")
    args = parser.parse_args()
    evaluate(
        args.checkpoint.resolve(),
        args.bucket,
        args.num_envs,
        args.seed,
        args.trace_output.resolve() if args.trace_output else None,
        args.trace_env,
        args.max_steps,
        args.delay_history,
        args.velocity_scale,
    )


if __name__ == "__main__":
    main()

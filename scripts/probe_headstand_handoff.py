"""Test whether the fixed headstand expert can recover entry-policy head plants.

The two policies use different action coordinates despite sharing the 61D
observation contract:

* entry/student: ``q_target = HOME + clip(a_new, -1, 1)``
* hold expert:   ``q_target = HEADSTAND + 0.4 * clip(a_old, -1, 1)``

This probe runs both policies in the transition environment and converts the
expert action exactly.  It also rewrites the previous-action observation block
for the expert, so the frozen expert continues to see its native old-action
coordinates after takeover.

Example:
  uv run scripts/probe_headstand_handoff.py \
    logs/rsl_rl/microduck_stand_to_headstand/<run>/model_1800.pt \
    logs/rsl_rl/microduck_headstand/<run>/model_1499.pt
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from mjlab_microduck.robot.headstand_pose import joint_targets
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_stand_to_headstand_env_cfg import _home_targets

TASK = "Mjlab-StandToHeadstand-Flat-MicroDuck"
PREVIOUS_ACTION_SLICE = slice(34, 48)
DEFAULT_TRIGGER_THRESHOLDS = (0.0, 0.30, 0.45, 0.55)


def _load_frozen_actor(actor: torch.nn.Module, checkpoint: Path, device: str) -> torch.nn.Module:
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    expert = copy.deepcopy(actor)
    expert.load_state_dict(state["actor_state_dict"], strict=True)
    expert.eval()
    for parameter in expert.parameters():
        parameter.requires_grad_(False)
    return expert


def _expert_action_offset(target_names: list[str], device: torch.device) -> torch.Tensor:
    home = _home_targets()
    target = joint_targets(home, "headstand")
    return torch.tensor(
        [target[name] - home[name] for name in target_names],
        dtype=torch.float32,
        device=device,
    )


def evaluate(
    entry_checkpoint: Path,
    expert_checkpoint: Path,
    num_envs_per_gate: int,
    seed: int,
    trigger_thresholds: tuple[float, ...],
) -> None:
    num_envs = num_envs_per_gate * len(trigger_thresholds)
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = num_envs
    cfg.auto_reset = False
    cfg.curriculum.clear()
    cfg.events["reset_stand_to_headstand"].params.update(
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
        str(entry_checkpoint),
        load_cfg={
            "actor": True,
            "critic": False,
            "optimizer": False,
            "iteration": False,
            "rnd": False,
        },
        map_location="cuda:0",
    )
    entry_policy = runner.get_inference_policy(device="cuda:0")
    expert = _load_frozen_actor(runner.alg.actor, expert_checkpoint, "cuda:0")

    action_term = base.action_manager.get_term("joint_pos")
    offset = _expert_action_offset(action_term.target_names, base.device)
    threshold = torch.tensor(trigger_thresholds, device=base.device).repeat_interleave(
        num_envs_per_gate
    )
    head_cfg = SceneEntityCfg("robot", body_names=("jaw_soft",))
    head_cfg.resolve(base.scene)

    taken_over = torch.zeros(num_envs, dtype=torch.bool, device=base.device)
    trigger_time = torch.full((num_envs,), float("nan"), device=base.device)
    old_previous_action = torch.zeros(num_envs, 14, device=base.device)
    strict_streak = torch.zeros(num_envs, device=base.device)
    longest_strict = torch.zeros_like(strict_streak)
    top_streak = torch.zeros_like(strict_streak)
    longest_top = torch.zeros_like(strict_streak)
    max_top_inverted = torch.full_like(strict_streak, -1.0)
    max_top_head_down = torch.full_like(strict_streak, -1.0)
    min_top_speed = torch.full_like(strict_streak, float("inf"))
    finite = torch.ones(num_envs, dtype=torch.bool, device=base.device)
    conversion_clip = torch.zeros(num_envs, device=base.device)
    conversion_samples = torch.zeros(num_envs, device=base.device)

    try:
        obs, _ = env.reset()
        for step in range(base.max_episode_length):
            with torch.inference_mode():
                entry_action = entry_policy(obs)
                expert_obs = obs.clone()
                expert_obs["actor"] = expert_obs["actor"].clone()
                expert_obs["actor"][:, PREVIOUS_ACTION_SLICE] = old_previous_action
                old_action = expert(expert_obs)
                converted = offset.unsqueeze(0) + 0.4 * old_action.clamp(-1.0, 1.0)
                action = torch.where(taken_over[:, None], converted, entry_action)

            active_before_step = taken_over.clone()
            obs, reward, dones, _ = env.step(action)
            base.scene.update(dt=0.0)  # Refresh final-frame contact sensor caches.

            # The expert's next observation must contain the old-coordinate
            # action that was just applied, not the converted deployment action.
            old_previous_action[active_before_step] = old_action[
                active_before_step
            ].clamp(-1.0, 1.0)
            conversion_clip += (
                active_before_step[:, None] & (converted.abs() > 1.0)
            ).float().sum(dim=1)
            conversion_samples += active_before_step.float() * converted.shape[1]

            supported, inverted, head_down, speed = mdp._headstand_state(base, head_cfg)
            newly_triggered = (
                ~taken_over & supported & (inverted >= threshold)
            )
            trigger_time = torch.where(
                newly_triggered,
                trigger_time.new_full(
                    trigger_time.shape, (step + 1) * base.step_dt
                ),
                trigger_time,
            )
            # At the first expert frame, express the entry policy's just-issued
            # target in old coordinates as closely as the old action clip allows.
            entry_applied = entry_action.clamp(-1.0, 1.0)
            old_previous_action[newly_triggered] = (
                (entry_applied[newly_triggered] - offset) / 0.4
            ).clamp(-1.0, 1.0)
            taken_over |= newly_triggered

            holding = mdp.strict_headstand_mask(base, head_cfg) & taken_over
            strict_streak = torch.where(
                holding, strict_streak + base.step_dt, 0.0
            )
            longest_strict = torch.maximum(longest_strict, strict_streak)

            top_after_handoff = supported & taken_over
            top_streak = torch.where(
                top_after_handoff, top_streak + base.step_dt, 0.0
            )
            longest_top = torch.maximum(longest_top, top_streak)
            max_top_inverted = torch.maximum(
                max_top_inverted,
                torch.where(
                    top_after_handoff,
                    inverted,
                    torch.full_like(inverted, -1.0),
                ),
            )
            max_top_head_down = torch.maximum(
                max_top_head_down,
                torch.where(
                    top_after_handoff,
                    head_down,
                    torch.full_like(head_down, -1.0),
                ),
            )
            min_top_speed = torch.minimum(
                min_top_speed,
                torch.where(
                    top_after_handoff,
                    speed,
                    torch.full_like(speed, float("inf")),
                ),
            )
            finite &= (
                torch.isfinite(obs["actor"]).all(dim=1)
                & torch.isfinite(reward)
                & torch.isfinite(action).all(dim=1)
            )
            if dones.any() and step + 1 < base.max_episode_length:
                raise RuntimeError(
                    "Unexpected early termination during handoff evaluation"
                )

        print(f"entry_checkpoint={entry_checkpoint}")
        print(f"expert_checkpoint={expert_checkpoint}")
        print(
            "expert_conversion_offset="
            + ",".join(f"{value:+.4f}" for value in offset.tolist())
        )
        for group, gate in enumerate(trigger_thresholds):
            lo = group * num_envs_per_gate
            hi = lo + num_envs_per_gate
            sl = slice(lo, hi)
            triggered = taken_over[sl]
            count = int(triggered.sum().item())
            success = triggered & (longest_strict[sl] >= 2.0)
            clip_fraction = (
                conversion_clip[sl].sum()
                / conversion_samples[sl].sum().clamp_min(1.0)
            )
            trigger_filled = torch.nan_to_num(
                trigger_time[sl], nan=cfg.episode_length_s
            )
            min_speed = min_top_speed[sl].nan_to_num(posinf=99.0)
            print(
                f"gate_inverted>={gate:.2f} "
                f"triggered={count}/{num_envs_per_gate} "
                f"success_2s={int(success.sum().item())}/{num_envs_per_gate} "
                f"finite={int(finite[sl].sum().item())}/{num_envs_per_gate} "
                f"trigger_s_p50={torch.quantile(trigger_filled, 0.5).item():.3f} "
                f"strict_hold_s_mean={longest_strict[sl].mean().item():.3f} "
                f"strict_hold_s_p50={torch.quantile(longest_strict[sl], 0.5).item():.3f} "
                f"top_streak_s_p50={torch.quantile(longest_top[sl], 0.5).item():.3f} "
                f"top_inv_max_mean={max_top_inverted[sl].mean().item():.3f} "
                f"top_head_max_mean={max_top_head_down[sl].mean().item():.3f} "
                f"top_speed_min_p50={torch.quantile(min_speed, 0.5).item():.3f} "
                f"conversion_clip={clip_fraction.item():.4f}"
            )
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("entry_checkpoint", type=Path)
    parser.add_argument("expert_checkpoint", type=Path)
    parser.add_argument("--num-envs-per-gate", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--trigger-thresholds",
        type=float,
        nargs="+",
        default=DEFAULT_TRIGGER_THRESHOLDS,
    )
    args = parser.parse_args()
    evaluate(
        args.entry_checkpoint.resolve(),
        args.expert_checkpoint.resolve(),
        args.num_envs_per_gate,
        args.seed,
        tuple(args.trigger_thresholds),
    )


if __name__ == "__main__":
    main()

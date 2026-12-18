"""Collect dynamically valid entry-policy states around first exclusive head contact.

Each saved row keeps one correlated simulator state: full qpos/qvel, the action
that produced it, transition-frontier state, and gate diagnostics.  Root
position is stored relative to the source environment origin so rows can be
replayed in any vectorized environment slot.

The default offsets are control steps relative to first exclusive top-of-head
support (20 ms per step): -2 through +15 (−40 ms through +300 ms).

Example:
  uv run scripts/collect_headplant_states.py path/to/model_1800.pt \
    --output data/headstand/headplant_states.npz --num-envs 256 --batches 4
"""

from __future__ import annotations

import argparse
import json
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
DEFAULT_OFFSETS = tuple(range(-2, 16))


def _allocate(
    num_envs: int,
    offsets: tuple[int, ...],
    nq: int,
    nv: int,
    action_dim: int,
    delay_history_len: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    shape = (num_envs, len(offsets))
    return {
        "qpos": torch.zeros(*shape, nq, device=device),
        "qvel": torch.zeros(*shape, nv, device=device),
        "last_action": torch.zeros(*shape, action_dim, device=device),
        "action_history": torch.zeros(
            *shape, delay_history_len, action_dim, device=device
        ),
        "actuator_lag": torch.zeros(*shape, dtype=torch.int16, device=device),
        "frontier_fraction": torch.zeros(*shape, device=device),
        "inverted": torch.zeros(*shape, device=device),
        "head_down": torch.zeros(*shape, device=device),
        "speed": torch.zeros(*shape, device=device),
        "supported": torch.zeros(*shape, dtype=torch.bool, device=device),
        "other_contact": torch.zeros(*shape, dtype=torch.bool, device=device),
        "valid": torch.zeros(*shape, dtype=torch.bool, device=device),
    }


def _copy_rows(
    storage: dict[str, torch.Tensor],
    slot: int,
    rows: torch.Tensor,
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    last_action: torch.Tensor,
    action_history: torch.Tensor,
    actuator_lag: torch.Tensor,
    frontier: torch.Tensor,
    inverted: torch.Tensor,
    head_down: torch.Tensor,
    speed: torch.Tensor,
    supported: torch.Tensor,
    other_contact: torch.Tensor,
) -> None:
    if not rows.any():
        return
    storage["qpos"][rows, slot] = qpos[rows]
    storage["qvel"][rows, slot] = qvel[rows]
    storage["last_action"][rows, slot] = last_action[rows]
    storage["action_history"][rows, slot] = action_history[rows]
    storage["actuator_lag"][rows, slot] = actuator_lag[rows].to(torch.int16)
    storage["frontier_fraction"][rows, slot] = frontier[rows]
    storage["inverted"][rows, slot] = inverted[rows]
    storage["head_down"][rows, slot] = head_down[rows]
    storage["speed"][rows, slot] = speed[rows]
    storage["supported"][rows, slot] = supported[rows]
    storage["other_contact"][rows, slot] = other_contact[rows]
    storage["valid"][rows, slot] = True


def _flatten_batch(
    storage: dict[str, torch.Tensor],
    offsets: tuple[int, ...],
    origins: torch.Tensor,
) -> dict[str, np.ndarray]:
    valid = storage.pop("valid")
    env_ids, slots = valid.nonzero(as_tuple=True)
    out: dict[str, np.ndarray] = {}
    for name, value in storage.items():
        selected = value[env_ids, slots].clone()
        if name == "qpos":
            selected[:, :3] -= origins[env_ids]
        out[name] = selected.detach().cpu().numpy()
    offset_tensor = torch.tensor(offsets, device=valid.device, dtype=torch.int16)
    out["offset_steps"] = offset_tensor[slots].cpu().numpy()
    out["source_env"] = env_ids.to(torch.int32).cpu().numpy()
    return out


def collect(
    checkpoint: Path,
    output: Path,
    num_envs: int,
    batches: int,
    seed: int,
    offsets: tuple[int, ...],
) -> None:
    if 0 not in offsets or tuple(sorted(set(offsets))) != offsets:
        raise ValueError("offsets must be unique, sorted, and include 0")
    min_offset, max_offset = offsets[0], offsets[-1]
    if min_offset > 0:
        raise ValueError("at least one non-positive offset is required")

    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = num_envs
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

    qpos = base.sim.data.qpos
    qvel = base.sim.data.qvel
    action_dim = env.num_actions
    asset = base.scene["robot"]
    if len(asset.actuators) != 1 or asset.actuators[0]._delay_buffer is None:
        raise RuntimeError("Expected one delayed BAM actuator")
    actuator = asset.actuators[0]
    delay = actuator._delay_buffer
    delay_history_len = delay._buffer.max_length
    actuator_joint_ids = actuator.target_ids
    previous_count = max(0, -min_offset)
    history: list[dict[str, torch.Tensor]] = []
    collected: list[dict[str, np.ndarray]] = []
    triggered_total = 0

    try:
        for batch in range(batches):
            storage = _allocate(
                num_envs,
                offsets,
                qpos.shape[1],
                qvel.shape[1],
                action_dim,
                delay_history_len,
                base.device,
            )
            history.clear()
            triggered = torch.zeros(
                num_envs, dtype=torch.bool, device=base.device
            )
            trigger_step = torch.full(
                (num_envs,), -10_000, dtype=torch.long, device=base.device
            )
            # The vector wrapper has no seed keyword. The environment was seeded
            # at construction; subsequent resets advance that deterministic RNG
            # stream, giving reproducible but distinct batches.
            obs, _ = env.reset()

            for step in range(base.max_episode_length):
                with torch.inference_mode():
                    action = policy(obs)
                obs, _, dones, _ = env.step(action)
                # env.step() refreshes Warp sensor values after its reward pass,
                # but contact sensors may still cache the pre-forward result.
                base.scene.update(dt=0.0)

                supported, inverted, head_down, speed = mdp._headstand_state(
                    base, head_cfg
                )
                other = mdp._sensor_any_contact(base, "headstand_other_contact")
                frontier = (base._sth_max / np.pi).clamp(0.0, 1.0)
                # BAM delays absolute position targets. Store the same history
                # back in HOME-relative policy coordinates so replay can apply
                # the newly sampled episode's encoder bias rather than leaking
                # the source episode's bias.
                absolute_history = delay._buffer.buffer
                default = asset.data.default_joint_pos[:, actuator_joint_ids]
                bias = asset.data.encoder_bias[:, actuator_joint_ids]
                raw_action_history = (
                    absolute_history
                    + bias.unsqueeze(1)
                    - default.unsqueeze(1)
                )
                snapshot = {
                    "qpos": qpos.clone(),
                    "qvel": qvel.clone(),
                    "last_action": base.action_manager.action.clone(),
                    "action_history": raw_action_history.clone(),
                    "actuator_lag": delay.current_lags.clone(),
                    "frontier": frontier.clone(),
                    "inverted": inverted.clone(),
                    "head_down": head_down.clone(),
                    "speed": speed.clone(),
                    "supported": supported.clone(),
                    "other": other.clone(),
                }

                newly_triggered = ~triggered & supported
                if newly_triggered.any():
                    trigger_step[newly_triggered] = step
                    for offset in offsets:
                        if offset >= 0:
                            continue
                        history_index = len(history) + offset
                        if history_index < 0:
                            continue
                        prior = history[history_index]
                        _copy_rows(
                            storage,
                            offsets.index(offset),
                            newly_triggered,
                            prior["qpos"],
                            prior["qvel"],
                            prior["last_action"],
                            prior["action_history"],
                            prior["actuator_lag"],
                            prior["frontier"],
                            prior["inverted"],
                            prior["head_down"],
                            prior["speed"],
                            prior["supported"],
                            prior["other"],
                        )
                    triggered |= newly_triggered

                relative_step = step - trigger_step
                for slot, offset in enumerate(offsets):
                    if offset < 0:
                        continue
                    rows = triggered & (relative_step == offset)
                    _copy_rows(
                        storage,
                        slot,
                        rows,
                        snapshot["qpos"],
                        snapshot["qvel"],
                        snapshot["last_action"],
                        snapshot["action_history"],
                        snapshot["actuator_lag"],
                        snapshot["frontier"],
                        snapshot["inverted"],
                        snapshot["head_down"],
                        snapshot["speed"],
                        snapshot["supported"],
                        snapshot["other"],
                    )

                history.append(snapshot)
                if len(history) > previous_count:
                    history.pop(0)
                if dones.any() and step + 1 < base.max_episode_length:
                    raise RuntimeError(
                        "Unexpected early termination while collecting head plants"
                    )
                if triggered.all() and step >= int(trigger_step.max()) + max_offset:
                    break

            triggered_count = int(triggered.sum().item())
            triggered_total += triggered_count
            batch_rows = _flatten_batch(storage, offsets, base.scene.env_origins)
            batch_rows["source_batch"] = np.full(
                len(batch_rows["offset_steps"]), batch, dtype=np.int16
            )
            collected.append(batch_rows)
            print(
                f"batch={batch + 1}/{batches} triggered={triggered_count}/{num_envs} "
                f"rows={len(batch_rows['offset_steps'])}"
            )

        merged = {
            key: np.concatenate([batch[key] for batch in collected], axis=0)
            for key in collected[0]
        }
        metadata = {
            "schema": 1,
            "task": TASK,
            "checkpoint": str(checkpoint),
            "seed": seed,
            "num_envs": num_envs,
            "batches": batches,
            "trigger": "first exclusive loaded head-top contact",
            "contact_snapshot": "post-step sensor cache refreshed from final state",
            "step_dt": base.step_dt,
            "offsets": list(offsets),
            "qpos_root_position": "relative_to_env_origin",
            "last_action": "entry policy action that produced this state",
            "action_history": "oldest_to_newest HOME-relative raw actions for the BAM delay buffer",
            "actuator_lag_units": "physics_steps",
            "actuator_delay_history_len": delay_history_len,
            "triggered_episodes": triggered_total,
            "total_episodes": num_envs * batches,
        }
        merged["metadata_json"] = np.array(json.dumps(metadata, sort_keys=True))
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, **merged)

        print(f"saved={output} rows={len(merged['offset_steps'])}")
        for offset in offsets:
            rows = merged["offset_steps"] == offset
            print(
                f"offset={offset:+d} n={int(rows.sum())} "
                f"supported={merged['supported'][rows].mean():.3f} "
                f"other={merged['other_contact'][rows].mean():.3f} "
                f"inverted_mean={merged['inverted'][rows].mean():.3f} "
                f"inverted_p90={np.quantile(merged['inverted'][rows], 0.9):.3f} "
                f"head_mean={merged['head_down'][rows].mean():.3f} "
                f"speed_p50={np.quantile(merged['speed'][rows], 0.5):.3f}"
            )
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/headstand/headplant_states.npz"),
    )
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--offsets", type=int, nargs="+", default=DEFAULT_OFFSETS
    )
    args = parser.parse_args()
    collect(
        args.checkpoint.resolve(),
        args.output.resolve(),
        args.num_envs,
        args.batches,
        args.seed,
        tuple(args.offsets),
    )


if __name__ == "__main__":
    main()

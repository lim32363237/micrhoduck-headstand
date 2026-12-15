"""Approximate a fixed-headstand expert under HOME-relative actions.

Ignoring action clipping, the coordinate change is:

  old: q_target = headstand_reference + 0.4 * a_old
  new: q_target = HOME + a_new
  a_new = (headstand_reference - HOME) + 0.4 * a_old

The old runtime clips ``a_old`` before applying its scale, so transforming only
the final affine layer cannot be exactly equivalent when the old raw output is
outside [-1, 1].  The result is a warm-start seed that must be re-trained and
validated under the new task, not a deployable converted expert.

The script also transforms the action-history slices of both observation
normalizers and clears Adam moments for parameters whose coordinates changed.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import torch

from mjlab_microduck.robot.headstand_pose import joint_targets
from mjlab_microduck.robot.microduck_constants import HOME_FRAME, get_standup_spec

ACTOR_ACTION_SLICE = slice(34, 48)
CRITIC_ACTION_SLICE = slice(37, 51)
OLD_SCALE = 0.4


def _home_targets() -> dict[str, float]:
    return {
        joint.name: next(
            value
            for pattern, value in HOME_FRAME.joint_pos.items()
            if re.fullmatch(pattern, joint.name)
        )
        for joint in get_standup_spec().joints
        if joint.name != "trunk_base_freejoint"
    }


def _transform_normalizer(
    state: dict[str, torch.Tensor],
    prefix: str,
    action_slice: slice,
    bias: torch.Tensor,
) -> None:
    mean = state[f"{prefix}._mean"]
    var = state[f"{prefix}._var"]
    std = state[f"{prefix}._std"]
    mean[:, action_slice] = bias + OLD_SCALE * mean[:, action_slice]
    var[:, action_slice] *= OLD_SCALE**2
    std[:, action_slice] *= OLD_SCALE


def convert(source: Path, destination: Path) -> None:
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    actor = checkpoint["actor_state_dict"]
    critic = checkpoint["critic_state_dict"]

    home_map = _home_targets()
    target_map = joint_targets(home_map, "headstand")
    # Actor action order is the compiled actuator order used throughout this repo.
    names = [
        "left_hip_yaw",
        "left_hip_roll",
        "left_hip_pitch",
        "left_knee",
        "left_ankle",
        "neck_pitch",
        "head_pitch",
        "head_yaw",
        "head_roll",
        "right_hip_yaw",
        "right_hip_roll",
        "right_hip_pitch",
        "right_knee",
        "right_ankle",
    ]
    bias = torch.tensor([target_map[name] - home_map[name] for name in names])
    if bias.abs().max().item() >= 1.0:
        raise ValueError("Converted expert bias exceeds the new ±1 action contract")

    actor["mlp.6.weight"] *= OLD_SCALE
    actor["mlp.6.bias"] = bias.to(actor["mlp.6.bias"]) + OLD_SCALE * actor["mlp.6.bias"]
    actor["distribution.std_param"] *= OLD_SCALE
    _transform_normalizer(actor, "obs_normalizer", ACTOR_ACTION_SLICE, bias)
    _transform_normalizer(critic, "obs_normalizer", CRITIC_ACTION_SLICE, bias)

    checkpoint["iter"] = 0
    # rsl_rl requires an optimizer state when --agent.resume is used.  Preserve
    # the state for parameters whose coordinates did not change, but clear Adam
    # moments on the transformed actor output weight/bias and std (indices
    # 0/7/8 in PPO's stable actor-then-critic parameter order).
    optimizer_state = checkpoint["optimizer_state_dict"]["state"]
    for index in (0, 7, 8):
        optimizer_state[index]["exp_avg"].zero_()
        optimizer_state[index]["exp_avg_sq"].zero_()
        optimizer_state[index]["step"].zero_()
    checkpoint.setdefault("infos", {})["action_map_conversion"] = {
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "old_scale": OLD_SCALE,
        "new_scale": 1.0,
        "new_offset": "HOME",
        "output_bias": bias.tolist(),
        "actor_action_obs_slice": [ACTOR_ACTION_SLICE.start, ACTOR_ACTION_SLICE.stop],
        "critic_action_obs_slice": [CRITIC_ACTION_SLICE.start, CRITIC_ACTION_SLICE.stop],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, destination)
    print(destination)
    print(f"max_abs_output_bias={bias.abs().max().item():.6f}")
    print(f"sha256={hashlib.sha256(destination.read_bytes()).hexdigest()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.source.resolve(), args.destination.resolve())


if __name__ == "__main__":
    main()

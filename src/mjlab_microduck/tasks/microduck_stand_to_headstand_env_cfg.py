"""Autonomous normal-stand → exclusive head-top headstand → hold task.

This is deliberately separate from the near-target Headstand hold expert.  It
uses reverse-curriculum reset states, but no timed pose trajectory or waypoint
reward: the policy is free to discover the maneuver and is paid only for new,
supported sagittal progress and increases in its strict-hold frontier.
"""

import math
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    MetricsTermCfg,
    RewardTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.robot.headstand_pose import HEADSTAND_PITCH_DEG, joint_targets
from mjlab_microduck.robot.microduck_constants import HOME_FRAME
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_headstand_env_cfg import (
    MicroduckHeadstandRlCfg,
    make_microduck_headstand_env_cfg,
)

EPISODE_LENGTH_S = 6.0

# Collision-clear root-height envelope measured from the final enabled meshes.
# These are reset candidates, not a desired trajectory.  The non-monotonic
# shape is load-bearing: affine z interpolation penetrates the floor by >2 cm.
CLEARANCE_PROGRESS = (
    0.00,
    0.10,
    0.20,
    0.30,
    0.40,
    0.45,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    0.95,
    1.00,
)
CLEARANCE_HEIGHT = (
    0.1182,
    0.1204,
    0.1125,
    0.0951,
    0.0700,
    0.0553,
    0.0768,
    0.1150,
    0.1403,
    0.1504,
    0.1446,
    0.1360,
    0.1366,
)

# Slow reverse curriculum.  Retain easy endpoint samples throughout to prevent
# forgetting while normal-standing coverage grows.
SPAWN_STAGES = (
    # iteration, standing, transition, target, transition minimum progress
    (0, 0.00, 0.55, 0.45, 0.75),
    (400, 0.00, 0.65, 0.35, 0.55),
    (800, 0.05, 0.70, 0.25, 0.55),
    (1200, 0.10, 0.70, 0.20, 0.45),
    # Hold this mix through the last-mile study: enough standing starts to
    # exercise full entry, with 30% goal resets protecting endpoint balance.
    (1600, 0.20, 0.60, 0.20, 0.35),
    (2200, 0.40, 0.50, 0.10, 0.05),
    (3000, 0.70, 0.25, 0.05, 0.05),
    (3800, 0.80, 0.15, 0.05, 0.05),
)


def _home_targets() -> dict[str, float]:
    # Avoid repeatedly compiling MjSpec objects while constructing cfgs.  HOME
    # has one bilateral regex for hip yaw and exact wrapped names otherwise.
    targets = {
        pattern.removeprefix(".*").removesuffix(".*"): value
        for pattern, value in HOME_FRAME.joint_pos.items()
    }
    hip_yaw = targets.pop("hip_yaw")
    targets["left_hip_yaw"] = hip_yaw
    targets["right_hip_yaw"] = hip_yaw
    return targets


def make_microduck_stand_to_headstand_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Build the transition task while preserving the fixed-pose expert task."""
    cfg = make_microduck_headstand_env_cfg(play=play)
    cfg.episode_length_s = EPISODE_LENGTH_S
    if play:
        cfg.scene.num_envs = 1

    # Standard deployment contract: zero action means HOME.  The hold expert's
    # target+0.4 mapping is converted at checkpoint level before transfer.
    action = cfg.actions["joint_pos"]
    assert isinstance(action, JointPositionActionCfg)
    action.use_default_offset = True
    action.offset = 0.0
    action.scale = 1.0

    home = _home_targets()
    target = joint_targets(home, "headstand")
    cfg.events.pop("reset_headstand")
    cfg.events["reset_stand_to_headstand"] = EventTermCfg(
        func=mdp.reset_stand_to_headstand_state,
        mode="reset",
        params={
            "home_targets": home,
            "headstand_targets": target,
            "clearance_progress": CLEARANCE_PROGRESS,
            "clearance_height": CLEARANCE_HEIGHT,
            "standing_prob": 1.0 if play else SPAWN_STAGES[0][1],
            "transition_prob": 0.0 if play else SPAWN_STAGES[0][2],
            "target_prob": 0.0 if play else SPAWN_STAGES[0][3],
            "transition_progress_min": 0.75 if play else SPAWN_STAGES[0][4],
            "transition_progress_max": 0.85,
            "target_progress_min": 0.95,
            "target_progress_max": 1.0,
            "standing_z": 0.1182,
            "pitch_target_deg": HEADSTAND_PITCH_DEG,
            "tilt_noise_deg": 0.0 if play else 2.0,
            "joint_noise": 0.0 if play else 0.03,
            "height_noise": 0.0 if play else 0.001,
            "transition_omega_range": (0.0, 0.0) if play else (0.0, 2.0),
            "yaw_range": (0.0, 0.0) if play else (-math.pi, math.pi),
        },
    )

    # Fixed-total task rewards: no waypoint annuity and no completion jackpot.
    cfg.rewards = {
        "entry_progress": RewardTermCfg(
            func=mdp.stand_to_headstand_progress,
            weight=6.0,
            params={"max_paid_rate": 5.0},
        ),
        # Local bootstrap for the exact standing state. It is active only before
        # the first 45° frontier and therefore cannot become a spin annuity.
        "entry_forward_rate": RewardTermCfg(
            func=mdp.stand_to_headstand_forward_rate,
            weight=1.0,
            params={"rate_norm": 2.0},
        ),
        "quality_frontier": RewardTermCfg(
            func=mdp.stand_to_headstand_quality_frontier,
            weight=6.0,
            params={
                "activation_angle_deg": 150.0,
                "inversion_target": math.cos(math.radians(35.0)),
                "head_down_target": math.cos(math.radians(30.0)),
                "max_paid_rate": 2.0,
                "asset_cfg": SceneEntityCfg("robot", body_names=("jaw_soft",)),
            },
        ),
        # SELF-NEGATING: positive weight produces a penalty. It is gated to the
        # exclusive-head last mile, leaving the fast transit untaxed.
        "settling_penalty": RewardTermCfg(
            func=mdp.stand_to_headstand_settling_penalty,
            weight=0.2,
            params={
                "activation_angle_deg": 150.0,
                "inversion_min": 0.30,
                "speed_free": 0.8,
                "max_excess": 4.0,
                "asset_cfg": SceneEntityCfg("robot", body_names=("jaw_soft",)),
            },
        ),
        "hold_frontier": RewardTermCfg(
            func=mdp.StandToHeadstandHoldFrontier,
            weight=12.0,
            params={
                "hold_target_s": 4.0,
                "asset_cfg": SceneEntityCfg("robot", body_names=("jaw_soft",)),
            },
        ),
        "self_collisions": cfg.rewards["self_collisions"],
        "action_rate_l2": cfg.rewards["action_rate_l2"],
    }
    cfg.rewards["self_collisions"].weight = -0.1
    cfg.rewards["action_rate_l2"].weight = 0.0

    # Metrics explicitly separate mixed reverse starts from the real objective.
    head = SceneEntityCfg("robot", body_names=("jaw_soft",))
    cfg.metrics = {
        "headstand_longest_hold_s": MetricsTermCfg(
            func=mdp.HeadstandLongestHold,
            params={"asset_cfg": deepcopy(head)},
            reduce="last",
        ),
        "entry_progress_fraction": MetricsTermCfg(
            func=mdp.stand_to_headstand_frontier_metric,
            reduce="last",
        ),
        "spawn_progress_fraction": MetricsTermCfg(
            func=mdp.stand_to_headstand_spawn_progress,
            reduce="last",
        ),
        "standing_start": MetricsTermCfg(
            func=mdp.stand_to_headstand_spawn_standing,
            reduce="last",
        ),
        "standing_start_success": MetricsTermCfg(
            func=mdp.StandStartHeadstandSuccess,
            params={"asset_cfg": deepcopy(head), "required_hold_s": 0.5},
            reduce="last",
        ),
        "standing_start_longest_hold_s": MetricsTermCfg(
            func=mdp.StandStartLongestHeadstand,
            params={"asset_cfg": deepcopy(head)},
            reduce="last",
        ),
    }

    cfg.curriculum.clear()
    if not play:
        cfg.curriculum["stand_to_headstand_spawn_mix"] = CurriculumTermCfg(
            func=mdp.event_param_curriculum,
            params={
                "event_name": "reset_stand_to_headstand",
                "param_stages": [
                    {
                        "step": iteration * 24,
                        "params": {
                            "standing_prob": standing,
                            "transition_prob": transition,
                            "target_prob": target_prob,
                            "transition_progress_min": min_progress,
                        },
                    }
                    for iteration, standing, transition, target_prob, min_progress in SPAWN_STAGES
                ],
            },
        )
        cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
            func=mdp.reward_weight,
            params={
                "reward_name": "action_rate_l2",
                "weight_stages": [
                    {"step": 0, "weight": 0.0},
                    {"step": 2500 * 24, "weight": -0.02},
                    {"step": 3500 * 24, "weight": -0.05},
                ],
            },
        )

    cfg.terminations["nan_state"].params["sensor_names"] = (
        "headstand_top_contact",
        "headstand_other_contact",
    )
    return cfg


MicroduckStandToHeadstandRlCfg = deepcopy(MicroduckHeadstandRlCfg)
MicroduckStandToHeadstandRlCfg.experiment_name = "microduck_stand_to_headstand"
MicroduckStandToHeadstandRlCfg.run_name = "standing_to_headstand"
MicroduckStandToHeadstandRlCfg.actor.distribution_cfg["init_std"] = 0.3
MicroduckStandToHeadstandRlCfg.algorithm.entropy_coef = 0.001
MicroduckStandToHeadstandRlCfg.algorithm.symmetry_cfg = None
MicroduckStandToHeadstandRlCfg.clip_actions = 1.0
MicroduckStandToHeadstandRlCfg.max_iterations = 4000
MicroduckStandToHeadstandRlCfg.save_interval = 100
MicroduckStandToHeadstandRlCfg.upload_model = False

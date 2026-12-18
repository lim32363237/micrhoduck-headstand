"""Dynamic head-plant → strict headstand recovery slice.

The full standing policy reaches exclusive head-top contact reliably but arrives
at roughly 7.4 rad/s and falls through it.  The static hold expert cannot recover
those states (0/256 handoff successes), so this task trains the missing catch on
complete qpos/qvel/action-delay states collected from real standing rollouts.

This is a training slice, not a deployable second policy.  A successful recovery
checkpoint is warm-started back into StandToHeadstand and accepted only on the
normal-standing battery.
"""

from copy import deepcopy

from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    MetricsTermCfg,
    RewardTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_stand_to_headstand_env_cfg import (
    MicroduckStandToHeadstandRlCfg,
    make_microduck_stand_to_headstand_env_cfg,
)

HEADPLANT_DATASET = "data/headstand/headplant_states_model_1800_sensor_fresh.npz"

# Iteration, offset lo/hi (20 ms), min inversion, max source speed, replay
# velocity scale.  The base reset is always near-target; replay_prob overwrites
# 70% of it, retaining 30% endpoint balance throughout.
RECOVERY_STAGES = (
    (0, 0, 0, 0.55, 6.0, 0.25),
    (250, 0, 1, 0.45, 7.0, 0.40),
    (550, -1, 1, 0.35, 9.0, 0.55),
    (900, -2, 2, 0.20, 12.0, 0.75),
    (1350, -2, 3, -1.0, 20.0, 1.00),
)


def make_microduck_headstand_recovery_env_cfg(play: bool = False):
    cfg = make_microduck_stand_to_headstand_env_cfg(play=play)
    cfg.episode_length_s = 4.0

    # Recovery uses the same HOME-relative deployment action coordinates.  The
    # specialized term differs only during reset, when it consumes a staged
    # action so the first 61D observation matches the replayed physical state.
    action = cfg.actions["joint_pos"]
    cfg.actions["joint_pos"] = mdp.ReplayJointPositionActionCfg(**vars(action))

    # Base reset supplies the retained 30% target bucket.  The replay event runs
    # after it (dict insertion order) and overwrites its sampled 70% subset.
    reset = cfg.events["reset_stand_to_headstand"].params
    reset.update(
        standing_prob=0.0,
        transition_prob=0.0,
        target_prob=1.0,
        target_progress_min=0.95,
        target_progress_max=1.0,
        transition_omega_range=(0.0, 0.0),
    )
    stage = RECOVERY_STAGES[0]
    cfg.events["reset_stand_to_headstand_replay"] = EventTermCfg(
        func=mdp.reset_stand_to_headstand_replay,
        mode="reset",
        params={
            "dataset_path": HEADPLANT_DATASET,
            "replay_prob": 0.0 if play else 0.70,
            "offset_range": (stage[1], stage[2]),
            "min_inverted": stage[3],
            "max_speed": stage[4],
            "min_frontier": 150.0 / 180.0,
            "require_supported": True,
            "require_no_other_contact": True,
            "velocity_scale": stage[5],
        },
    )

    # Entry rewards are already-paid at replay spawn.  Keep last-mile quality,
    # settling, hold, and collision terms exactly aligned with the full task.
    cfg.rewards.pop("entry_forward_rate")
    cfg.rewards.pop("settling_penalty")
    cfg.rewards["braking_frontier"] = RewardTermCfg(
        func=mdp.StandToHeadstandBrakingFrontier,
        weight=6.0,
        params={
            "activation_angle_deg": 150.0,
            "inversion_min": 0.30,
            "speed_target": 0.8,
            "max_paid_rate": 2.0,
            "asset_cfg": SceneEntityCfg("robot", body_names=("jaw_soft",)),
        },
    )

    cfg.metrics["replay_start"] = MetricsTermCfg(
        func=mdp.stand_to_headstand_spawn_replay,
        reduce="last",
    )

    cfg.curriculum.clear()
    if not play:
        cfg.curriculum["headplant_recovery_difficulty"] = CurriculumTermCfg(
            func=mdp.event_param_curriculum,
            params={
                "event_name": "reset_stand_to_headstand_replay",
                "param_stages": [
                    {
                        "step": iteration * 24,
                        "params": {
                            "offset_range": (offset_lo, offset_hi),
                            "min_inverted": min_inverted,
                            "max_speed": max_speed,
                            "velocity_scale": velocity_scale,
                        },
                    }
                    for (
                        iteration,
                        offset_lo,
                        offset_hi,
                        min_inverted,
                        max_speed,
                        velocity_scale,
                    ) in RECOVERY_STAGES
                ],
            },
        )
    return cfg


MicroduckHeadstandRecoveryRlCfg = deepcopy(MicroduckStandToHeadstandRlCfg)
MicroduckHeadstandRecoveryRlCfg.experiment_name = "microduck_headstand_recovery"
MicroduckHeadstandRecoveryRlCfg.run_name = "dynamic_headplant_recovery"
MicroduckHeadstandRecoveryRlCfg.max_iterations = 1800
MicroduckHeadstandRecoveryRlCfg.save_interval = 100

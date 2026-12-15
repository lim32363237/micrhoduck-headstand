"""Train headstand balance from near the inverted pose on flat ground."""

from copy import deepcopy
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg, MetricsTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.spec_config import CollisionCfg

from mjlab_microduck.robot.headstand_pose import (
    HEADSTAND_PITCH_DEG,
    HEADSTAND_SPAWN_Z,
    joint_targets,
)
from mjlab_microduck.robot.microduck_constants import (
    HOME_FRAME,
    MICRODUCK_STANDUP_ROBOT_CFG,
    get_standup_spec,
)
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_roulade_env_cfg import (
    MicroduckRouladeRlCfg,
    make_microduck_roulade_env_cfg,
)

_TOP_GEOM = "headstand_top_collision"
_OTHER_GEOM_PATTERN = r"^(headstand_other_\d+_collision|left_foot_collision|right_foot_collision)$"
_HEADSTAND_COLLISION = CollisionCfg(
    geom_names_expr=(r".*_collision",),
    condim={rf"^{_TOP_GEOM}$": 3, r"^(left|right)_foot_collision$": 3, r".*_collision$": 1},
    priority={rf"^{_TOP_GEOM}$": 1, r"^(left|right)_foot_collision$": 1},
    friction={rf"^{_TOP_GEOM}$": (1.0,), r"^(left|right)_foot_collision$": (1.0,)},
)


def get_headstand_spec():
    """Name the contact meshes in this task's ground-contact model."""
    spec = get_standup_spec()
    top_count = 0
    for i, geom in enumerate(spec.geoms):
        if geom.contype == 0 and geom.conaffinity == 0:
            continue
        if geom.meshname == "top_head_shell":
            geom.name = _TOP_GEOM
            top_count += 1
        elif geom.name not in ("left_foot_collision", "right_foot_collision"):
            geom.name = f"headstand_other_{i}_collision"
    if top_count != 1:
        raise ValueError(f"Expected one head-top collider, found {top_count}")
    return spec


def make_microduck_headstand_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_roulade_env_cfg(play=play)
    cfg.episode_length_s = 3.0
    if play:
        cfg.scene.num_envs = 1

    cfg.scene.entities = {
        "robot": replace(
            MICRODUCK_STANDUP_ROBOT_CFG,
            spec_fn=get_headstand_spec,
            collisions=(_HEADSTAND_COLLISION,),
        )
    }
    cfg.scene.sensors = tuple(
        sensor for sensor in cfg.scene.sensors if sensor.name in ("self_collision", "feet_ground_contact")
    ) + (
        ContactSensorCfg(
            name="headstand_top_contact",
            primary=ContactMatch(mode="geom", pattern=f"^{_TOP_GEOM}$", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
        ),
        ContactSensorCfg(
            name="headstand_other_contact",
            primary=ContactMatch(mode="geom", pattern=_OTHER_GEOM_PATTERN, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found",),
            reduce="none",
            num_slots=1,
        ),
    )

    home = {
        pattern.removeprefix(".*").removesuffix(".*"): value
        for pattern, value in HOME_FRAME.joint_pos.items()
    }
    hip_yaw = home.pop("hip_yaw")
    home["left_hip_yaw"] = hip_yaw
    home["right_hip_yaw"] = hip_yaw
    target = joint_targets(home, "headstand")
    action = cfg.actions["joint_pos"]
    action.use_default_offset = False
    action.offset = target
    action.scale = 0.4

    for name in ("reset_base", "reset_robot_joints", "set_roulade_state"):
        cfg.events.pop(name)
    cfg.events["reset_headstand"] = EventTermCfg(
        func=mdp.reset_headstand_state,
        mode="reset",
        params={
            "joint_targets": target,
            "spawn_z": HEADSTAND_SPAWN_Z,
            "pitch_deg": HEADSTAND_PITCH_DEG,
            "tilt_noise_deg": 0.0 if play else 2.0,
            "joint_noise": 0.0 if play else 0.03,
        },
    )

    cfg.rewards = {name: cfg.rewards[name] for name in ("action_rate_l2", "self_collisions")}
    cfg.rewards["action_rate_l2"].weight = -0.02
    cfg.rewards["headstand_hold"] = RewardTermCfg(
        func=mdp.headstand_hold_reward,
        weight=4.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("jaw_soft",))},
    )
    cfg.metrics["headstand_longest_hold_s"] = MetricsTermCfg(
        func=mdp.HeadstandLongestHold,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("jaw_soft",))},
        reduce="last",
    )
    cfg.terminations["nan_state"].params["sensor_names"] = ("headstand_top_contact",)
    cfg.curriculum.clear()
    return cfg


MicroduckHeadstandRlCfg = deepcopy(MicroduckRouladeRlCfg)
MicroduckHeadstandRlCfg.experiment_name = "microduck_headstand"
MicroduckHeadstandRlCfg.run_name = "headstand_hold"
MicroduckHeadstandRlCfg.actor.distribution_cfg["init_std"] = 0.18
MicroduckHeadstandRlCfg.algorithm.symmetry_cfg = None
MicroduckHeadstandRlCfg.clip_actions = 1.0
MicroduckHeadstandRlCfg.max_iterations = 1500
MicroduckHeadstandRlCfg.save_interval = 100
MicroduckHeadstandRlCfg.upload_model = False

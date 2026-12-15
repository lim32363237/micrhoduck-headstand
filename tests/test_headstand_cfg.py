"""Headstand configuration and contact-gated hold reward checks."""

import math
import re
from types import SimpleNamespace

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.robot.headstand_pose import HEAD_TOP_AXIS
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_headstand_env_cfg import (
    make_microduck_headstand_env_cfg,
)


def test_headstand_config_names_colliders_and_uses_matching_reset_targets():
    cfg = make_microduck_headstand_env_cfg()
    spec = cfg.scene.entities["robot"].build().spec
    colliders = {
        geom.name: geom for geom in spec.geoms if geom.contype or geom.conaffinity
    }
    sensors = {sensor.name: sensor for sensor in cfg.scene.sensors}
    top = sensors["headstand_top_contact"].primary.pattern
    other = sensors["headstand_other_contact"].primary.pattern
    top_geoms = [geom for name, geom in colliders.items() if re.fullmatch(top, name)]
    assert [geom.meshname for geom in top_geoms] == ["top_head_shell"]
    assert top_geoms[0].condim == 3
    assert top_geoms[0].friction[0] == 1.0
    assert all(bool(re.fullmatch(top, name)) != bool(re.fullmatch(other, name)) for name in colliders)
    assert "set_roulade_state" not in cfg.events
    reset = cfg.events["reset_headstand"].params
    assert cfg.actions["joint_pos"].offset == reset["joint_targets"]
    assert len(reset["joint_targets"]) == 14
    joint_ranges = {joint.name: tuple(joint.range) for joint in spec.joints}
    assert all(
        joint_ranges[name][0] <= target <= joint_ranges[name][1]
        for name, target in reset["joint_targets"].items()
    )


def test_headstand_reward_and_hold_require_exclusive_head_top_support():
    a, _, c = HEAD_TOP_AXIS
    half_angle = (math.pi - math.atan2(a, c)) / 2
    head_quat = [math.cos(half_angle), 0.0, math.sin(half_angle), 0.0]
    data = SimpleNamespace(
        root_link_quat_w=torch.tensor([[0.0, 0, 1, 0]] * 3 + [[1.0, 0, 0, 0]]),
        body_link_quat_w=torch.tensor([[head_quat]] * 4),
        root_link_ang_vel_w=torch.zeros(4, 3),
    )
    sensors = {
        "headstand_top_contact": SimpleNamespace(data=SimpleNamespace(
            force=torch.tensor([[[0.0, 0, 6]], [[0.0, 0, 6]], [[0.0, 0, 0]], [[0.0, 0, 6]]]),
        )),
        "headstand_other_contact": SimpleNamespace(data=SimpleNamespace(found=torch.tensor([[0], [1], [0], [0]]))),
    }
    env = SimpleNamespace(num_envs=4, step_dt=0.02, device="cpu")
    env.scene = type("Scene", (dict,), {})(robot=SimpleNamespace(data=data))
    env.scene.sensors = sensors
    asset = SceneEntityCfg("robot", body_ids=[0])
    reward = mdp.headstand_hold_reward(env, asset)
    assert reward[0] > 0.99
    assert torch.count_nonzero(reward[1:]) == 0

    metric = mdp.HeadstandLongestHold(None, env)
    metric(env, asset)
    torch.testing.assert_close(metric(env, asset), torch.tensor([0.04, 0.0, 0.0, 0.0]))
    data.root_link_ang_vel_w[0, 0] = 2.0
    torch.testing.assert_close(metric(env, asset), torch.tensor([0.04, 0.0, 0.0, 0.0]))
    metric.reset(torch.tensor([0]))
    torch.testing.assert_close(metric(env, asset), torch.zeros(4))

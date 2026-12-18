"""Regression tests for the normal-standing → headstand transition task."""

import math
from types import SimpleNamespace

import pytest
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_headstand_env_cfg import (
    make_microduck_headstand_env_cfg,
)
from mjlab_microduck.tasks.microduck_stand_to_headstand_env_cfg import (
    EPISODE_LENGTH_S,
    SPAWN_STAGES,
    MicroduckStandToHeadstandRlCfg,
    make_microduck_stand_to_headstand_env_cfg,
)


def test_transition_task_preserves_hold_expert_and_uses_deployment_actions():
    hold = make_microduck_headstand_env_cfg()
    entry = make_microduck_stand_to_headstand_env_cfg()
    play = make_microduck_stand_to_headstand_env_cfg(play=True)

    assert "reset_headstand" in hold.events
    assert "reset_stand_to_headstand" not in hold.events
    assert hold.actions["joint_pos"].use_default_offset is False
    assert hold.actions["joint_pos"].scale == 0.4

    assert "reset_headstand" not in entry.events
    assert "reset_stand_to_headstand" in entry.events
    assert entry.actions["joint_pos"].use_default_offset is True
    assert entry.actions["joint_pos"].offset == 0.0
    assert entry.actions["joint_pos"].scale == 1.0
    assert entry.episode_length_s == EPISODE_LENGTH_S
    assert MicroduckStandToHeadstandRlCfg.experiment_name == "microduck_stand_to_headstand"

    params = play.events["reset_stand_to_headstand"].params
    assert (params["standing_prob"], params["transition_prob"], params["target_prob"]) == (1.0, 0.0, 0.0)
    assert play.curriculum == {}


def test_spawn_curriculum_is_normalized_monotonic_and_keeps_reverse_coverage():
    cfg = make_microduck_stand_to_headstand_env_cfg()
    stages = cfg.curriculum["stand_to_headstand_spawn_mix"].params["param_stages"]
    assert [stage["step"] for stage in stages] == [row[0] * 24 for row in SPAWN_STAGES]
    standing = []
    minimum = []
    for stage in stages:
        params = stage["params"]
        probs = [params[name] for name in ("standing_prob", "transition_prob", "target_prob")]
        assert sum(probs) == pytest.approx(1.0)
        assert probs[1] + probs[2] >= 0.20
        standing.append(probs[0])
        minimum.append(params["transition_progress_min"])
    assert standing == sorted(standing)
    assert minimum == sorted(minimum, reverse=True)


def test_reward_signs_and_stage_zero_weights_are_safe():
    cfg = make_microduck_stand_to_headstand_env_cfg()
    assert cfg.rewards["entry_progress"].weight > 0
    assert cfg.rewards["entry_forward_rate"].weight > 0
    assert cfg.rewards["quality_frontier"].weight > 0
    assert cfg.rewards["settling_penalty"].weight > 0  # func returns <= 0
    assert cfg.rewards["hold_frontier"].weight > 0
    assert cfg.rewards["self_collisions"].weight < 0
    assert cfg.rewards["action_rate_l2"].weight == 0.0
    stages = cfg.curriculum["action_rate_weight"].params["weight_stages"]
    assert stages[0] == {"step": 0, "weight": 0.0}
    assert all(stage["weight"] <= 0.0 for stage in stages)


def test_reset_targets_and_clearance_envelope_are_complete():
    cfg = make_microduck_stand_to_headstand_env_cfg()
    reset = cfg.events["reset_stand_to_headstand"].params
    spec = cfg.scene.entities["robot"].build().spec
    servo_names = {
        joint.name for joint in spec.joints if joint.name != "trunk_base_freejoint" and not joint.name.startswith("passive_")
    }
    assert set(reset["home_targets"]) == servo_names
    assert set(reset["headstand_targets"]) == servo_names
    assert len(reset["clearance_progress"]) == len(reset["clearance_height"])
    assert tuple(reset["clearance_progress"]) == tuple(sorted(reset["clearance_progress"]))
    assert min(reset["clearance_height"]) > 0.05
    assert max(reset["clearance_height"]) < 0.16


def _fake_frontier_env(*, omega_y=0.0, support=True, lateral_z=0.0):
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    if lateral_z:
        angle = math.asin(lateral_z)
        quat = torch.tensor([[math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0]])
    data = SimpleNamespace(
        root_link_ang_vel_b=torch.tensor([[0.0, omega_y, 0.0]]),
        root_link_quat_w=quat,
    )
    robot = SimpleNamespace(data=data)
    sensors = {
        "headstand_top_contact": SimpleNamespace(data=SimpleNamespace(found=torch.tensor([[int(support)]]))),
        "headstand_other_contact": SimpleNamespace(data=SimpleNamespace(found=torch.tensor([[0]]))),
    }
    scene = type("Scene", (dict,), {})(robot=robot)
    scene.sensors = sensors
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        step_dt=0.02,
        common_step_counter=1,
        scene=scene,
    )
    return env


def test_progress_is_supported_sagittal_monotonic_and_not_repaid():
    env = _fake_frontier_env(omega_y=2.0)
    reward = mdp.stand_to_headstand_progress(env)
    assert reward.item() > 0.0

    # Multiple reads in one control step do not integrate twice.
    assert mdp.stand_to_headstand_progress(env).item() == 0.0

    # Backtracking cannot pay and cannot lower the max frontier.
    env.common_step_counter += 1
    env.scene["robot"].data.root_link_ang_vel_b[:, 1] = -2.0
    assert mdp.stand_to_headstand_progress(env).item() == 0.0

    unsupported = _fake_frontier_env(omega_y=2.0, support=False)
    assert mdp.stand_to_headstand_progress(unsupported).item() == 0.0

    shoulder = _fake_frontier_env(omega_y=2.0, lateral_z=0.95)
    assert mdp.stand_to_headstand_progress(shoulder).item() == 0.0


def test_forward_rate_bootstrap_is_early_supported_and_sagittal_only():
    env = _fake_frontier_env(omega_y=2.0)
    assert mdp.stand_to_headstand_forward_rate(env).item() == pytest.approx(1.0)
    env._sth_max.fill_(math.radians(45.0))
    env.common_step_counter += 1
    assert mdp.stand_to_headstand_forward_rate(env).item() == 0.0

    unsupported = _fake_frontier_env(omega_y=2.0, support=False)
    assert mdp.stand_to_headstand_forward_rate(unsupported).item() == 0.0
    shoulder = _fake_frontier_env(omega_y=2.0, lateral_z=0.95)
    assert mdp.stand_to_headstand_forward_rate(shoulder).item() == 0.0


def test_quality_frontier_arms_without_jackpot_and_only_pays_improvement(monkeypatch):
    env = _fake_frontier_env()
    mdp._stand_to_headstand_state(env)
    env._sth_max.fill_(math.pi)
    state = {
        "supported": torch.tensor([True]),
        "inverted": torch.tensor([0.70]),
        "head_down": torch.tensor([0.70]),
        "speed": torch.tensor([1.5]),
    }
    monkeypatch.setattr(
        mdp,
        "_headstand_state",
        lambda _env, _asset_cfg: (
            state["supported"],
            state["inverted"],
            state["head_down"],
            state["speed"],
        ),
    )

    # Reverse-curriculum states baseline first contact instead of paying a reset
    # jackpot; camping at the same state remains zero.
    env._sth_quality_baseline_on_contact.fill_(True)
    assert mdp.stand_to_headstand_quality_frontier(env).item() == 0.0
    env.common_step_counter += 1
    assert mdp.stand_to_headstand_quality_frontier(env).item() == 0.0

    # Improving only the already-better factor cannot compensate for the worse
    # factor in the min composite; improving the bottleneck pays exactly once.
    state["inverted"] = torch.tensor([0.80])
    env.common_step_counter += 1
    assert mdp.stand_to_headstand_quality_frontier(env).item() == 0.0
    state["head_down"] = torch.tensor([0.75])
    env.common_step_counter += 1
    assert mdp.stand_to_headstand_quality_frontier(env).item() > 0.0
    state["head_down"] = torch.tensor([0.65])
    env.common_step_counter += 1
    assert mdp.stand_to_headstand_quality_frontier(env).item() == 0.0
    state["head_down"] = torch.tensor([0.75])
    env.common_step_counter += 1
    assert mdp.stand_to_headstand_quality_frontier(env).item() == 0.0


def test_quality_frontier_pays_first_earned_contact_for_standing_start(monkeypatch):
    env = _fake_frontier_env()
    mdp._stand_to_headstand_state(env)
    env._sth_max.fill_(math.pi)
    env._sth_quality_baseline_on_contact.fill_(False)
    monkeypatch.setattr(
        mdp,
        "_headstand_state",
        lambda _env, _asset_cfg: (
            torch.tensor([True]),
            torch.tensor([0.70]),
            torch.tensor([0.70]),
            torch.tensor([1.5]),
        ),
    )
    assert mdp.stand_to_headstand_quality_frontier(env).item() > 0.0
    env.common_step_counter += 1
    assert mdp.stand_to_headstand_quality_frontier(env).item() == 0.0


def test_settling_penalty_is_negative_and_only_active_at_head_last_mile(monkeypatch):
    env = _fake_frontier_env()
    mdp._stand_to_headstand_state(env)
    state = {
        "supported": torch.tensor([True]),
        "inverted": torch.tensor([0.75]),
        "head_down": torch.tensor([0.80]),
        "speed": torch.tensor([1.5]),
    }
    monkeypatch.setattr(
        mdp,
        "_headstand_state",
        lambda _env, _asset_cfg: (
            state["supported"],
            state["inverted"],
            state["head_down"],
            state["speed"],
        ),
    )

    env._sth_max.fill_(math.radians(140))
    assert mdp.stand_to_headstand_settling_penalty(env).item() == 0.0
    env._sth_max.fill_(math.pi)
    assert mdp.stand_to_headstand_settling_penalty(env).item() < 0.0
    state["speed"] = torch.tensor([0.8])
    assert mdp.stand_to_headstand_settling_penalty(env).item() == 0.0
    state["speed"] = torch.tensor([1.5])
    state["supported"] = torch.tensor([False])
    assert mdp.stand_to_headstand_settling_penalty(env).item() == 0.0


def test_piecewise_clearance_interpolation_uses_nonmonotonic_envelope():
    x = torch.tensor([0.0, 0.5, 0.8, 1.0])
    values = mdp._piecewise_linear(
        x,
        (0.0, 0.5, 0.8, 1.0),
        (0.118, 0.077, 0.150, 0.137),
    )
    torch.testing.assert_close(values, torch.tensor([0.118, 0.077, 0.150, 0.137]))
    assert values[2] > values[0] > values[1]


def test_nan_guard_covers_transition_contact_sensors():
    cfg = make_microduck_stand_to_headstand_env_cfg()
    assert set(cfg.terminations["nan_state"].params["sensor_names"]) == {
        "headstand_top_contact",
        "headstand_other_contact",
    }
    assert isinstance(cfg.metrics["standing_start_success"].params["asset_cfg"], SceneEntityCfg)

"""Regression tests for empirical dynamic head-plant recovery training."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_headstand_recovery_env_cfg import (
    HEADPLANT_DATASET,
    RECOVERY_STAGES,
    MicroduckHeadstandRecoveryRlCfg,
    make_microduck_headstand_recovery_env_cfg,
)


def test_recovery_cfg_retains_target_resets_and_uses_replay_actions():
    cfg = make_microduck_headstand_recovery_env_cfg()
    play = make_microduck_headstand_recovery_env_cfg(play=True)
    base = cfg.events["reset_stand_to_headstand"].params
    replay = cfg.events["reset_stand_to_headstand_replay"].params

    assert isinstance(cfg.actions["joint_pos"], mdp.ReplayJointPositionActionCfg)
    assert cfg.actions["joint_pos"].use_default_offset is True
    assert cfg.actions["joint_pos"].scale == 1.0
    assert (base["standing_prob"], base["transition_prob"], base["target_prob"]) == (
        0.0,
        0.0,
        1.0,
    )
    assert replay["dataset_path"] == HEADPLANT_DATASET
    assert replay["replay_prob"] == pytest.approx(0.70)
    assert play.events["reset_stand_to_headstand_replay"].params["replay_prob"] == 0.0
    assert MicroduckHeadstandRecoveryRlCfg.experiment_name == "microduck_headstand_recovery"


def test_recovery_curriculum_expands_to_unscaled_real_states():
    cfg = make_microduck_headstand_recovery_env_cfg()
    stages = cfg.curriculum["headplant_recovery_difficulty"].params["param_stages"]
    assert [stage["step"] for stage in stages] == [row[0] * 24 for row in RECOVERY_STAGES]
    params = [stage["params"] for stage in stages]
    assert params[0]["velocity_scale"] < params[-1]["velocity_scale"] == 1.0
    assert params[0]["offset_range"] == (0, 0)
    assert params[-1]["offset_range"][0] < 0
    assert params[-1]["offset_range"][1] > 0
    assert [p["min_inverted"] for p in params] == sorted(
        [p["min_inverted"] for p in params], reverse=True
    )
    assert [p["max_speed"] for p in params] == sorted(
        p["max_speed"] for p in params
    )


def test_recovery_rewards_replace_escapeable_speed_tax_with_frontier():
    cfg = make_microduck_headstand_recovery_env_cfg()
    assert "settling_penalty" not in cfg.rewards
    assert "braking_frontier" in cfg.rewards
    assert cfg.rewards["braking_frontier"].weight > 0
    assert cfg.rewards["hold_frontier"].weight > 0
    assert cfg.rewards["quality_frontier"].weight > 0
    assert "entry_forward_rate" not in cfg.rewards


def _fake_braking_env():
    robot = SimpleNamespace(
        data=SimpleNamespace(
            root_link_ang_vel_b=torch.zeros(1, 3),
            root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        )
    )
    scene = type("Scene", (dict,), {})(robot=robot)
    scene.sensors = {}
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        step_dt=0.02,
        common_step_counter=1,
        scene=scene,
    )
    mdp._stand_to_headstand_state(env)
    env._sth_max.fill_(math.pi)
    return env


def test_braking_frontier_baselines_then_pays_only_new_supported_reduction(monkeypatch):
    env = _fake_braking_env()
    state = {
        "supported": torch.tensor([True]),
        "inverted": torch.tensor([0.7]),
        "head": torch.tensor([0.7]),
        "speed": torch.tensor([6.0]),
    }
    monkeypatch.setattr(
        mdp,
        "_headstand_state",
        lambda _env, _cfg: (
            state["supported"],
            state["inverted"],
            state["head"],
            state["speed"],
        ),
    )
    frontier = mdp.StandToHeadstandBrakingFrontier(None, env)

    # Incoming speed establishes the baseline; no reset/contact jackpot.
    assert frontier(env).item() == 0.0
    # A new lower speed pays; camping or regressing does not.
    state["speed"] = torch.tensor([5.0])
    env.common_step_counter += 1
    assert frontier(env).item() > 0.0
    env.common_step_counter += 1
    assert frontier(env).item() == 0.0
    state["speed"] = torch.tensor([5.5])
    env.common_step_counter += 1
    assert frontier(env).item() == 0.0
    # Losing support does not pay, but also cannot escape a negative tax because
    # this reward is nonnegative by construction.
    state["speed"] = torch.tensor([4.0])
    state["supported"] = torch.tensor([False])
    env.common_step_counter += 1
    assert frontier(env).item() == 0.0
    state["supported"] = torch.tensor([True])
    env.common_step_counter += 1
    assert frontier(env).item() > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA MuJoCo Warp")
def test_recovery_reset_restores_finite_state_action_and_bam_history():
    cfg = load_env_cfg("Mjlab-HeadstandRecovery-Flat-MicroDuck")
    cfg.scene.num_envs = 32
    cfg.seed = 42
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        obs, _ = env.reset()
        replay = env._sth_spawn_replay
        assert 0 < replay.sum() < env.num_envs
        assert obs["actor"].shape == (env.num_envs, 61)
        assert torch.isfinite(obs["actor"]).all()
        assert torch.isfinite(env.sim.data.qpos).all()
        assert torch.isfinite(env.sim.data.qvel).all()

        action_term = env.action_manager.get_term("joint_pos")
        torch.testing.assert_close(
            obs["actor"][replay, 34:48], env.action_manager.action[replay]
        )
        torch.testing.assert_close(
            action_term.raw_action[replay], env.action_manager.action[replay]
        )
        actuator = env.scene["robot"].actuators[0]
        delay = actuator._delay_buffer
        assert (delay._buffer.current_length[replay] == delay._buffer.max_length).all()
        assert ((delay.current_lags[replay] >= 3) & (delay.current_lags[replay] <= 6)).all()

        # The frame appended by reset should leave the delayed-target queue in
        # captured chronological form. Its newest raw target equals last_action.
        chronological = delay._buffer.buffer[replay]
        default = env.scene["robot"].data.default_joint_pos[replay][
            :, actuator.target_ids
        ]
        bias = env.scene["robot"].data.encoder_bias[replay][
            :, actuator.target_ids
        ]
        newest_raw = chronological[:, -1] + bias - default
        torch.testing.assert_close(
            newest_raw, env.action_manager.action[replay], atol=2e-6, rtol=0.0
        )

        obs, reward, terminated, timeouts, _ = env.step(
            torch.zeros(env.num_envs, 14, device=env.device)
        )
        assert torch.isfinite(obs["actor"]).all()
        assert torch.isfinite(reward).all()
        assert not terminated.any()
        assert not timeouts.any()
    finally:
        env.close()


def test_recovery_dataset_has_expected_dynamic_schema():
    dataset = np.load(HEADPLANT_DATASET, allow_pickle=False)
    metadata = json.loads(str(dataset["metadata_json"]))
    assert dataset["qpos"].shape[1] == 21
    assert dataset["qvel"].shape[1] == 20
    assert dataset["last_action"].shape[1] == 14
    assert dataset["action_history"].shape[1:] == (7, 14)
    assert np.isfinite(dataset["qpos"]).all()
    assert np.isfinite(dataset["qvel"]).all()
    assert set(np.unique(dataset["offset_steps"])) == set(range(-2, 16))
    assert metadata["contact_snapshot"] == (
        "post-step sensor cache refreshed from final state"
    )


def test_braking_frontier_total_payout_is_capped(monkeypatch):
    env = _fake_braking_env()
    speed = torch.tensor([6.0])
    monkeypatch.setattr(
        mdp,
        "_headstand_state",
        lambda _env, _cfg: (
            torch.tensor([True]),
            torch.tensor([0.7]),
            torch.tensor([0.7]),
            speed,
        ),
    )
    frontier = mdp.StandToHeadstandBrakingFrontier(None, env)
    assert frontier(env, max_paid_rate=100.0).item() == 0.0
    total = 0.0
    for value in (5.0, 4.0, 3.0, 2.0, 0.8, 0.2):
        speed.fill_(value)
        env.common_step_counter += 1
        total += frontier(env, max_paid_rate=100.0).item() * env.step_dt
    assert total == pytest.approx(1.0)

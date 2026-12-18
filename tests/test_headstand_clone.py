"""Standing-only PPO and the shape/time contract of demonstrations."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scripts.clone_headstand import train
from scripts.finetune_headstand import make_finetune_cfg


def test_ppo_refinement_only_rewards_strict_hold():
    cfg, agent = make_finetune_cfg(SimpleNamespace(seed=1, num_envs=64, lr=1e-5))
    reset = cfg.events["reset_stand_to_headstand"].params
    assert [reset[k + "_prob"] for k in ("standing", "transition", "target")] == [
        1.0,
        0.0,
        0.0,
    ]
    assert not cfg.curriculum
    assert {k for k, v in cfg.rewards.items() if v.weight} == {
        "hold_frontier",
        "self_collisions",
    }
    assert cfg.rewards["hold_frontier"].weight > 0
    assert cfg.rewards["self_collisions"].weight < 0
    assert cfg.actions["joint_pos"].use_default_offset
    assert cfg.actions["joint_pos"].scale == agent.clip_actions == 1.0
    assert agent.algorithm.schedule == "fixed"


def test_bc_freezes_holdout_and_rejects_shifted_actions(tmp_path):
    obs = np.zeros((60, 10, 61), dtype=np.float32)
    frames = np.zeros((60, 10, 83), dtype=np.float32)
    obs[:, :, 0] = np.arange(10)
    args = SimpleNamespace(
        seed=5,
        device="cpu",
        entry=tmp_path / "base.pt",
        data=tmp_path / "data.npz",
        out=tmp_path,
        methods=["scratch"],
        steps=[1],
    )
    torch.save(
        {
            "actor_state_dict": {"distribution.std_param": torch.ones(14)},
            "optimizer_state_dict": {"state": {0: 1}},
        },
        args.entry,
    )
    np.savez(args.data, actor_obs=obs, frames=frames)
    train(args)
    state = torch.load(tmp_path / "scratch_1.pt", weights_only=True)
    actor = state["actor_state_dict"]
    ids = torch.randperm(10, generator=torch.Generator().manual_seed(5))[2:]
    assert actor["obs_normalizer._mean"][0, 0].item() == pytest.approx(
        ids.float().mean().item()
    )
    assert actor["mlp.0.weight"].shape[1] == 61
    assert actor["mlp.6.weight"].shape[0] == 14
    assert not state["optimizer_state_dict"]["state"]
    obs[4, 0, 34] = 0.5
    np.savez(args.data, actor_obs=obs, frames=frames)
    with pytest.raises(AssertionError):
        train(args)

"""Short standing-only PPO refinement of a cloned actor. No teacher during training."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-StandToHeadstand-Flat-MicroDuck"


def make_finetune_cfg(args):
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.episode_length_s = 3.6
    cfg.curriculum.clear()
    cfg.events["reset_stand_to_headstand"].params.update(
        standing_prob=1.0,
        target_prob=0.0,
        transition_prob=0.0,
        transition_omega_range=(0.0, 0.0),
    )
    # Cloning already solves entry. Only reward increases in longest strict hold.
    for name in (
        "entry_progress",
        "entry_forward_rate",
        "quality_frontier",
        "settling_penalty",
    ):
        cfg.rewards[name].weight = 0.0
    agent = load_rl_cfg(TASK)
    agent.logger = "tensorboard"
    agent.save_interval = 25
    agent.algorithm.learning_rate = args.lr
    agent.algorithm.schedule = "fixed"
    agent.algorithm.entropy_coef = 0.0
    agent.algorithm.num_learning_epochs = 3
    return cfg, agent


def train(args):
    cfg, agent = make_finetune_cfg(args)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "settings.json").write_text(
        json.dumps(vars(args), default=str, indent=2)
    )
    base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(base, clip_actions=agent.clip_actions)
    runner = load_runner_cls(TASK)(
        env, asdict(agent), log_dir=str(args.out), device=base.device
    )
    try:
        runner.load(
            str(args.actor),
            load_cfg={
                "actor": True,
                "critic": False,
                "optimizer": False,
                "iteration": False,
                "rnd": False,
            },
            map_location=base.device,
        )
        actor = runner.alg.actor
        actor.obs_normalizer.until = 1
        with torch.no_grad():
            actor.distribution.std_param.fill_(args.std)
        runner.learn(
            num_learning_iterations=args.iterations, init_at_random_ep_len=False
        )
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--std", type=float, default=0.035)
    train(parser.parse_args())

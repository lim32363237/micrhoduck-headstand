"""GPU diagnostic. Search transient residuals on entry policy then hand off to expert."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from probe_headstand_handoff import (
    PREVIOUS_ACTION_SLICE,
    TASK,
    _expert_action_offset,
    _load_frozen_actor,
)

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.symmetry import microduck_vel_symmetry


def run(args):
    # First four groups intervene relative to baseline median (1.02 s).
    # Remaining groups wait for actual exclusive support.
    starts = [36, 41, 46, 49, 0, 2, 5]
    if args.early:
        starts = [0, 5, 10, 15, 20, 25, 30]
    block_steps = 8 if args.early else 4
    if args.validate:
        starts = [5] * 7
    n = len(starts) * args.population
    cfg = load_env_cfg(TASK)
    cfg.seed = args.seed
    cfg.scene.num_envs = n
    cfg.auto_reset = False
    cfg.curriculum.clear()
    reset = cfg.events["reset_stand_to_headstand"].params
    reset.update(
        standing_prob=1.0,
        target_prob=0.0,
        transition_prob=0.0,
        transition_omega_range=(0.0, 0.0),
        yaw_range=(0.0, 0.0),
    )
    if args.validate:
        reset["yaw_range"] = (-np.pi, np.pi)
    agent = load_rl_cfg(TASK)
    base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(base, clip_actions=agent.clip_actions)
    device = base.device
    runner = load_runner_cls(TASK)(env, asdict(agent), log_dir=None, device=device)
    entry = _load_frozen_actor(runner.alg.actor, args.entry, device)
    expert = _load_frozen_actor(runner.alg.actor, args.expert, device)
    offset = _expert_action_offset(
        base.action_manager.get_term("joint_pos").target_names, device
    )
    head = SceneEntityCfg("robot", body_names=("jaw_soft",))
    head.resolve(base.scene)
    robot = base.scene["robot"]
    args.out.mkdir(exist_ok=True, parents=True)
    mujoco.mj_saveModel(base.sim.mj_model, str(args.out / "model.mjb"), None)
    ids = torch.arange(n, device=device)
    group = ids // args.population
    start = torch.tensor(starts, device=device)[group]
    # Four 80 ms blocks. Last parameter controls expert interpolation.
    mean = torch.zeros(len(starts), 4, 15, device=device)
    mean[:, :, 14] = torch.linspace(0.05, 0.95, 4, device=device)
    std = torch.full_like(mean, 0.26)
    if args.refine:
        if not args.early:
            raise ValueError("Refinement expects an early search directory")
        for g, gen in enumerate((5, 4)):
            mean[g] = torch.as_tensor(
                np.load(args.refine / f"run{gen}.npz")["params"][g], device=device
            )
        std[:2] = 0.045
    if args.validate:
        blocks = (
            json.loads(args.validate.read_text())["blocks"]
            if args.validate.suffix == ".json"
            else np.load(args.validate)["params"][1]
        )
        mean[:] = torch.as_tensor(blocks, device=device)
    rounds = [0] if args.validate else range(0 if args.refine else -2, args.generations)
    for generation in rounds:
        if generation == -1:
            reset = base.event_manager.get_term_cfg("reset_stand_to_headstand").params
            reset.update(
                standing_prob=0.0,
                target_prob=1.0,
                target_progress_min=1.0,
                target_progress_max=1.0,
            )
        if generation == 0:
            reset.update(standing_prob=1.0, target_prob=0.0)
        obs, _ = env.reset()
        params = mean[group] + std[group] * torch.randn(n, 4, 15, device=device)
        params[:: args.population] = mean
        if args.refine and generation == 0:
            params = mean[group].clone()
        if args.validate:
            params = mean[group].clone()
            observations = []
            histories = []
        first = torch.full_like(ids, 1000)
        best = torch.zeros(n, device=device)
        streak = torch.zeros_like(best)
        longest = torch.zeros_like(best)
        prev = torch.zeros(n, 14, device=device)
        frames = []
        kicks = torch.tensor([-8, -4, -2, 0, 2, 4, 8], device=device)[group]
        steps = 151 if generation == -1 else (105 if generation == -2 else 180)
        for t in range(steps):
            if generation == -1 and t == 40:
                velocity = robot.data.root_link_vel_w.clone()
                velocity[:, 4] += kicks
                robot.write_root_link_velocity_to_sim(velocity)
            age = (
                t - start
                if args.early
                else t - torch.where(group < 4, start, first + start)
            )
            with torch.no_grad():
                action = entry(obs).clamp(-1, 1)
                if generation >= -1:
                    native = obs.clone()
                    native["actor"][:, PREVIOUS_ACTION_SLICE] = prev
                    old = expert(native).clamp(-1, 1)
                    block = params[ids, (age // block_steps).clamp(0, 3)]
                    blend = block[:, 14:15].clamp(0, 1)
                    target = offset + 0.4 * old
                    mixed = torch.lerp(action, target, blend) + block[:, :14]
                    if args.early:
                        _, pair = microduck_vel_symmetry(base, None, mixed)
                        symmetric = 0.5 * (mixed + pair[n:])
                        if args.validate:
                            # Full controller, no symmetry, no expert finish, entry only,
                            # no residual, no blend, and no symmetry or expert finish.
                            mixed = torch.where(
                                ((group == 1) | (group == 6))[:, None], mixed, symmetric
                            )
                            for g, ablation in [
                                (4, torch.lerp(action, target, blend)),
                                (5, action + block[:, :14]),
                            ]:
                                _, mirrors = microduck_vel_symmetry(
                                    base, None, ablation
                                )
                                mixed = torch.where(
                                    (group == g)[:, None],
                                    0.5 * (ablation + mirrors[n:]),
                                    mixed,
                                )
                            finish = torch.where(
                                ((group == 2) | (group == 6))[:, None], action, target
                            )
                            mixed = torch.where((group == 3)[:, None], action, mixed)
                            target = torch.where((group == 3)[:, None], action, finish)
                            observations.append(obs["actor"].clone())
                        else:
                            mixed = symmetric
                    if generation == -1:
                        action = target
                        prev = old
                    else:
                        action = torch.where((age >= 0)[:, None], mixed, action)
                        action = torch.where(
                            (age >= 4 * block_steps)[:, None], target, action
                        ).clamp(-1, 1)
                        prev = torch.where(
                            (age >= 0)[:, None],
                            ((action - offset) / 0.4).clamp(-1, 1),
                            prev,
                        )
            obs, _, done, _ = env.step(action)
            base.scene.update(dt=0.0)
            if args.validate:
                act = robot.actuators[0]
                bias = robot.data.encoder_bias[:, act.target_ids]
                home = robot.data.default_joint_pos[:, act.target_ids]
                histories.append(
                    act._delay_buffer._buffer.buffer + (bias - home)[:, None, :]
                )
            support, inv, head_down, speed = mdp._headstand_state(base, head)
            first = torch.where(support & (first == 1000), t + 1, first)
            strict = mdp.strict_headstand_mask(base, head)
            if generation == -1 and t < 40:
                strict = torch.zeros_like(strict)
            streak = (streak + 1) * strict
            longest = torch.maximum(longest, streak)
            quality = support * torch.exp(3 * (inv + head_down - 2) - 0.16 * speed)
            best = torch.maximum(best, quality)
            if generation != -1:
                q = base.sim.data.qpos.clone()
                q[:, :3] -= base.scene.env_origins
                feet = base.scene.sensors["feet_ground_contact"].data.force
                top = base.scene.sensors["headstand_top_contact"].data.force
                frames.append(
                    torch.cat(
                        [
                            q,
                            base.sim.data.qvel.clone(),
                            action,
                            robot.data.actuator_force.clone(),
                            feet.reshape(n, -1),
                            top.reshape(n, -1),
                            torch.stack([support, inv, head_down, speed, strict], 1),
                        ],
                        1,
                    )
                )
            if done.any():
                raise RuntimeError("unexpected termination")
        print(
            "generation",
            generation,
            "first_p50",
            first.median().item(),
            "max_hold_steps",
            longest.max().item(),
            "2s",
            int((longest >= 100).sum()),
            flush=True,
        )
        if generation == -1:
            print(
                "kick outcomes",
                [
                    (int(kicks[i]), int((longest[group == group[i]] >= 100).sum()))
                    for i in range(0, n, args.population)
                ],
                flush=True,
            )
            continue
        score = best + longest
        if not score.isfinite().all():
            raise ValueError("nonfinite rollout")
        elite = score.view(len(starts), -1).topk(args.population // 8).indices
        elite += ids[:: args.population, None]
        save = ids[:256] if generation == -2 else elite[:, 0]
        if args.validate:
            print("2s by controller", (longest.view(7, -1) >= 100).sum(1).tolist())
            passed = (longest >= 100).nonzero().flatten()
            np.savez_compressed(
                args.out / "success.npz",
                frames=torch.stack(frames)[:, passed].cpu().numpy(),
                actor_obs=torch.stack(observations)[:, passed].cpu().numpy(),
                history=torch.stack(histories)[:, passed].cpu().numpy(),
                group=group[passed].cpu().numpy(),
                first=first[passed].cpu().numpy(),
                lag=act._delay_buffer.current_lags[passed].cpu().numpy(),
            )
        np.savez_compressed(
            args.out / f"run{generation}.npz",
            frames=torch.stack(frames)[:, save].cpu().numpy(),
            first=first[save].cpu().numpy(),
            params=params[save].cpu().numpy(),
            scores=score.cpu().numpy(),
            lag=robot.actuators[0]._delay_buffer.current_lags[save].cpu().numpy(),
        )
        print(
            "best",
            score[elite[:, 0]].tolist(),
            "0.5s",
            (longest.view(len(starts), -1) >= 25).sum(1).tolist(),
            flush=True,
        )
        gates = torch.stack(frames)[:, :, -5:]
        aligned = (
            (gates[:, :, 0] > 0)
            & (gates[:, :, 1] >= 0.819153)
            & (gates[:, :, 2] >= 0.866026)
        )
        print(
            "aligned", aligned.any(0).view(len(starts), -1).sum(1).tolist(), flush=True
        )
        if generation >= 0 and not (args.refine and generation == 0):
            mean = params[elite].mean(1)
            std = params[elite].std(1).clamp_min(0.035)
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    parser.add_argument("expert", type=Path)
    parser.add_argument("--out", type=Path, default=Path("logs/diagnosis"))
    parser.add_argument(
        "--refine",
        type=Path,
        help="Recheck groups 0/1 from early runs 5/4 before local search",
    )
    parser.add_argument(
        "--early",
        action="store_true",
        help="Earlier bilateral residuals for 640 ms; use a separate --out",
    )
    parser.add_argument("--population", type=int, default=128)
    parser.add_argument("--generations", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--validate",
        type=Path,
        help="Test fixed early group 1 against ablations with random yaw",
    )
    args = parser.parse_args()
    if args.validate and (not args.early or args.refine):
        parser.error("validation uses --early without --refine")
    if args.population < 16:
        parser.error("population must be >=16")
    run(args)

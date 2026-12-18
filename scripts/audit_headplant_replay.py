"""Compare a freshly captured head plant with same-slot and cross-slot replay.

Example:
  uv run scripts/audit_headplant_replay.py \
    --num-envs 256 --source-env 0 --target-env 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from mjlab_microduck.tasks import mdp

TASK = "Mjlab-StandToHeadstand-Flat-MicroDuck"
DEFAULT_DATASET = Path(
    "data/headstand/headplant_states_model_1800_sensor_fresh.npz"
)


def _sensor_snapshot(
    env: ManagerBasedRlEnv, env_id: int, head_cfg: SceneEntityCfg
) -> dict:
    supported, inverted, head_down, speed = mdp._headstand_state(
        env, head_cfg
    )
    result = {
        "supported": bool(supported[env_id].item()),
        "inverted": float(inverted[env_id].item()),
        "head_down": float(head_down[env_id].item()),
        "speed": float(speed[env_id].item()),
    }
    for name in ("headstand_top_contact", "headstand_other_contact"):
        sensor_term = env.scene.sensors[name]
        sensor = sensor_term.data
        found = sensor.found[env_id].detach().cpu().tolist()
        result[f"{name}_found"] = found
        if name == "headstand_other_contact":
            result[f"{name}_found_by_primary"] = dict(
                zip(
                    (slot.primary_name for slot in sensor_term._slots),
                    found,
                    strict=True,
                )
            )
        if name == "headstand_top_contact":
            result["headstand_top_contact_force"] = (
                sensor.force[env_id].detach().cpu().tolist()
            )
    return result


def _contact_snapshot(env: ManagerBasedRlEnv, env_id: int) -> dict:
    data = env.sim.wp_data
    nacon = int(data.nacon.numpy()[0])
    world_ids = data.contact.worldid.numpy()[:nacon]
    geom_pairs = data.contact.geom.numpy()[:nacon]
    distances = data.contact.dist.numpy()[:nacon]
    contact_types = data.contact.type.numpy()[:nacon]
    efc_addresses = data.contact.efc_address.numpy()[:nacon]
    contacts = []
    indices = np.flatnonzero(world_ids == env_id)
    for index in indices:
        pair = [int(value) for value in geom_pairs[index]]
        contacts.append(
            {
                "geom_ids": pair,
                "geom_names": [
                    env.sim.mj_model.geom(geom_id).name for geom_id in pair
                ],
                "distance": float(distances[index]),
                "type": int(contact_types[index]),
                "efc_address": np.asarray(efc_addresses[index]).tolist(),
            }
        )
    return {"world_contact_count": int(len(indices)), "contacts": contacts}


def _forward_and_refresh_sensors(env: ManagerBasedRlEnv) -> None:
    env.sim.forward()
    env.scene.update(0.0)


def _model_snapshot(env: ManagerBasedRlEnv, env_ids: tuple[int, int]) -> dict:
    result = {}
    for name in sorted(env.sim.expanded_fields):
        values = np.asarray(getattr(env.sim.wp_model, name).numpy())
        if values.ndim == 0 or values.shape[0] != env.num_envs:
            continue
        source = values[env_ids[0]]
        target = values[env_ids[1]]
        if source.size == 0:
            continue
        result[name] = {
            "source": source.tolist(),
            "target": target.tolist(),
            "max_abs_delta": float(np.max(np.abs(source - target))),
        }
    return result


def _model_spread(env: ManagerBasedRlEnv) -> dict:
    result = {}
    for name in sorted(env.sim.expanded_fields):
        values = np.asarray(getattr(env.sim.wp_model, name).numpy())
        if values.ndim == 0 or values.shape[0] != env.num_envs or values.size == 0:
            continue
        result[name] = float(np.max(np.abs(values - values[0])))
    return result


def _model_fingerprints(env: ManagerBasedRlEnv) -> dict:
    fingerprints = {}
    for name in sorted(env.sim.expanded_fields):
        values = np.asarray(getattr(env.sim.wp_model, name).numpy())
        if values.ndim == 0 or values.shape[0] != env.num_envs or values.size == 0:
            continue
        fingerprints[name] = hashlib.sha256(values.tobytes()).hexdigest()
    origins = env.scene.env_origins.detach().cpu().numpy()
    fingerprints["env_origins"] = hashlib.sha256(origins.tobytes()).hexdigest()
    return fingerprints


def _read_dataset_row(path: Path, source_env: int) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as dataset:
        metadata = json.loads(str(dataset["metadata_json"]))
        matches = np.flatnonzero(
            (dataset["offset_steps"] == 0)
            & (dataset["source_batch"] == 0)
            & (dataset["source_env"] == source_env)
        )
        if len(matches) != 1:
            raise ValueError(
                f"Expected one offset-0 row for batch 0 env {source_env}; "
                f"found {len(matches)}"
            )
        index = int(matches[0])
        row = {
            key: dataset[key][index].copy()
            for key in (
                "qpos",
                "qvel",
                "last_action",
                "action_history",
                "actuator_lag",
                "frontier_fraction",
                "inverted",
                "head_down",
                "speed",
                "supported",
                "other_contact",
                "offset_steps",
            )
        }
        row["row_index"] = index
    return metadata, row


def _read_stage_candidates(path: Path, params: dict) -> list[dict]:
    with np.load(path, allow_pickle=False) as dataset:
        candidates = (
            (dataset["offset_steps"] >= params["offset_range"][0])
            & (dataset["offset_steps"] <= params["offset_range"][1])
            & (dataset["inverted"] >= params["min_inverted"])
            & (dataset["speed"] <= params["max_speed"])
            & (dataset["frontier_fraction"] >= params["min_frontier"])
        )
        if params["require_supported"]:
            candidates &= dataset["supported"].astype(bool)
        if params["require_no_other_contact"]:
            candidates &= ~dataset["other_contact"].astype(bool)
        indices = np.flatnonzero(candidates)
        fields = (
            "qpos",
            "qvel",
            "last_action",
            "action_history",
            "actuator_lag",
            "inverted",
            "head_down",
            "speed",
            "frontier_fraction",
            "supported",
            "other_contact",
            "offset_steps",
        )
        return [
            {
                "row_index": int(index),
                **{name: dataset[name][index].copy() for name in fields},
            }
            for index in indices
        ]


def _audit_actual_recovery_reset(
    row: dict,
    candidates: list[dict],
    velocity_scale: float,
    seed: int,
    num_envs: int,
) -> dict:
    with tempfile.TemporaryDirectory(prefix="headplant-audit-") as temp_dir:
        dataset_path = Path(temp_dir) / "single_row.npz"
        np.savez_compressed(
            dataset_path,
            **{
                key: np.expand_dims(row[key], axis=0)
                for key in (
                    "qpos",
                    "qvel",
                    "last_action",
                    "action_history",
                    "actuator_lag",
                    "frontier_fraction",
                    "inverted",
                    "head_down",
                    "speed",
                    "supported",
                    "other_contact",
                    "offset_steps",
                )
            },
        )

        cfg = load_env_cfg("Mjlab-HeadstandRecovery-Flat-MicroDuck")
        cfg.scene.num_envs = num_envs
        cfg.seed = seed
        cfg.curriculum.clear()
        replay_params = cfg.events["reset_stand_to_headstand_replay"].params
        replay_params.update(
            dataset_path=str(dataset_path),
            replay_prob=1.0,
            offset_range=(0, 0),
            min_inverted=-1.0,
            max_speed=float("inf"),
            min_frontier=0.0,
            require_supported=True,
            require_no_other_contact=True,
            velocity_scale=velocity_scale,
        )
        base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
        try:
            obs, _ = base.reset()
            replay = base._sth_spawn_replay
            if not torch.equal(replay, torch.ones_like(replay)):
                raise RuntimeError("Single-row replay reset did not select both envs")

            head_cfg = SceneEntityCfg("robot", body_names=("jaw_soft",))
            head_cfg.resolve(base.scene)
            expected_qpos = torch.as_tensor(
                row["qpos"], dtype=base.sim.data.qpos.dtype, device=base.device
            ).expand(num_envs, -1).clone()
            expected_qpos[:, :3] += base.scene.env_origins
            expected_qvel = torch.as_tensor(
                row["qvel"], dtype=base.sim.data.qvel.dtype, device=base.device
            ).expand(num_envs, -1) * velocity_scale
            supported, _, _, _ = mdp._headstand_state(base, head_cfg)
            top = mdp._sensor_any_contact(base, "headstand_top_contact")
            other = mdp._sensor_any_contact(base, "headstand_other_contact")
            if top is None or other is None:
                raise RuntimeError("Required headstand contact sensors are missing")
            invalid_ids = (~supported).nonzero().flatten()
            report = {
                "replay_mask": replay.detach().cpu().tolist(),
                "obs_finite": bool(torch.isfinite(obs["actor"]).all().item()),
                "qpos_max_abs_delta_by_env": (
                    base.sim.data.qpos.sub(expected_qpos)
                    .abs()
                    .amax(dim=1)
                    .detach()
                    .cpu()
                    .tolist()
                ),
                "qvel_max_abs_delta_by_env": (
                    base.sim.data.qvel.sub(expected_qvel)
                    .abs()
                    .amax(dim=1)
                    .detach()
                    .cpu()
                    .tolist()
                ),
                "sensor_counts": {
                    "top_contact": int(top.sum().item()),
                    "other_contact": int(other.sum().item()),
                    "exclusive_top_support": int((top & ~other).sum().item()),
                    "headstand_supported": int(supported.sum().item()),
                },
                "invalid_env_examples": [
                    {
                        "env_id": int(env_id),
                        "sensor": _sensor_snapshot(base, int(env_id), head_cfg),
                        "contacts": _contact_snapshot(base, int(env_id)),
                    }
                    for env_id in invalid_ids[:16].tolist()
                ],
                "model_field_spread_from_env0": _model_spread(base),
                "model_field_fingerprints": _model_fingerprints(base),
            }
            candidate_results = []
            origins = base.scene.env_origins
            for candidate in candidates:
                replay_qpos = torch.as_tensor(
                    candidate["qpos"],
                    dtype=base.sim.data.qpos.dtype,
                    device=base.device,
                ).expand(num_envs, -1).clone()
                replay_qpos[:, :3] += origins
                replay_qvel = torch.as_tensor(
                    candidate["qvel"],
                    dtype=base.sim.data.qvel.dtype,
                    device=base.device,
                ).expand(num_envs, -1) * velocity_scale
                base.sim.data.qpos[:] = replay_qpos
                base.sim.data.qvel[:] = replay_qvel
                _forward_and_refresh_sensors(base)
                candidate_supported, _, _, _ = mdp._headstand_state(
                    base, head_cfg
                )
                candidate_top = mdp._sensor_any_contact(
                    base, "headstand_top_contact"
                )
                candidate_other = mdp._sensor_any_contact(
                    base, "headstand_other_contact"
                )
                if candidate_top is None or candidate_other is None:
                    raise RuntimeError("Required headstand contact sensors are missing")
                bad_ids = (~candidate_supported).nonzero().flatten()
                candidate_results.append(
                    {
                        "row_index": candidate["row_index"],
                        "source_inverted": float(candidate["inverted"]),
                        "source_speed": float(candidate["speed"]),
                        "source_frontier_fraction": float(
                            candidate["frontier_fraction"]
                        ),
                        "post_reset_supported": int(candidate_supported.sum().item()),
                        "post_reset_top_contact": int(candidate_top.sum().item()),
                        "post_reset_other_contact": int(candidate_other.sum().item()),
                        "invalid_env_examples": [
                            {
                                "env_id": int(env_id),
                                "sensor": _sensor_snapshot(
                                    base, int(env_id), head_cfg
                                ),
                                "contacts": _contact_snapshot(base, int(env_id)),
                            }
                            for env_id in bad_ids[:3].tolist()
                        ],
                    }
                )
            report["stage_candidate_rows_tested"] = len(candidate_results)
            report["stage_candidate_validity"] = candidate_results
            return report
        finally:
            base.close()


def _audit_mixed_candidate_reset(
    candidates: list[dict], velocity_scale: float, seed: int, num_envs: int
) -> dict:
    if not candidates:
        raise ValueError("No stage-zero candidates to audit")
    field_names = (
        "qpos",
        "qvel",
        "last_action",
        "action_history",
        "actuator_lag",
        "inverted",
        "head_down",
        "speed",
        "frontier_fraction",
        "supported",
        "other_contact",
        "offset_steps",
    )
    with tempfile.TemporaryDirectory(prefix="headplant-mixed-audit-") as temp_dir:
        dataset_path = Path(temp_dir) / "stage_candidates.npz"
        np.savez_compressed(
            dataset_path,
            **{
                name: np.stack([candidate[name] for candidate in candidates])
                for name in field_names
            },
            original_row_index=np.asarray(
                [candidate["row_index"] for candidate in candidates],
                dtype=np.int64,
            ),
        )
        cfg = load_env_cfg("Mjlab-HeadstandRecovery-Flat-MicroDuck")
        cfg.scene.num_envs = num_envs
        cfg.seed = seed
        cfg.curriculum.clear()
        params = cfg.events["reset_stand_to_headstand_replay"].params
        params["dataset_path"] = str(dataset_path)
        params["replay_prob"] = 1.0
        base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
        try:
            obs, _ = base.reset()
            replay = base._sth_spawn_replay
            if not torch.equal(replay, torch.ones_like(replay)):
                raise RuntimeError("Mixed-row replay did not select all envs")
            head_cfg = SceneEntityCfg("robot", body_names=("jaw_soft",))
            head_cfg.resolve(base.scene)
            candidate_qpos = torch.as_tensor(
                np.stack([candidate["qpos"] for candidate in candidates]),
                dtype=base.sim.data.qpos.dtype,
                device=base.device,
            )
            candidate_qvel = torch.as_tensor(
                np.stack([candidate["qvel"] for candidate in candidates]),
                dtype=base.sim.data.qvel.dtype,
                device=base.device,
            ) * velocity_scale
            actual_qpos = base.sim.data.qpos.clone()
            actual_qpos[:, :3] -= base.scene.env_origins
            qpos_error = (
                actual_qpos[:, None, :] - candidate_qpos[None, :, :]
            ).abs().amax(dim=-1)
            qvel_error = (
                base.sim.data.qvel[:, None, :] - candidate_qvel[None, :, :]
            ).abs().amax(dim=-1)
            combined_error = torch.maximum(qpos_error, qvel_error)
            best_error, best_candidate = combined_error.min(dim=1)
            original_indices = torch.tensor(
                [candidate["row_index"] for candidate in candidates],
                dtype=torch.long,
                device=base.device,
            )
            assigned_rows = original_indices[best_candidate]

            supported, _, _, _ = mdp._headstand_state(base, head_cfg)
            top = mdp._sensor_any_contact(base, "headstand_top_contact")
            other = mdp._sensor_any_contact(base, "headstand_other_contact")
            if top is None or other is None:
                raise RuntimeError("Required headstand contact sensors are missing")
            row_results = []
            for candidate in candidates:
                env_ids = (assigned_rows == candidate["row_index"]).nonzero().flatten()
                if not len(env_ids):
                    continue
                row_results.append(
                    {
                        "row_index": candidate["row_index"],
                        "assigned_envs": int(len(env_ids)),
                        "supported": int(supported[env_ids].sum().item()),
                        "top_contact": int(top[env_ids].sum().item()),
                        "other_contact": int(other[env_ids].sum().item()),
                    }
                )
            bad_ids = (~supported).nonzero().flatten()
            report = {
                "replay_mask_all_true": bool(replay.all().item()),
                "obs_finite": bool(torch.isfinite(obs["actor"]).all().item()),
                "model_field_fingerprints": _model_fingerprints(base),
                "qpos_max_abs_match_error": float(qpos_error.min(dim=1).values.max().item()),
                "qvel_max_abs_match_error": float(qvel_error.min(dim=1).values.max().item()),
                "assigned_original_row_by_env": assigned_rows.detach().cpu().tolist(),
                "sensor_counts": {
                    "top_contact": int(top.sum().item()),
                    "other_contact": int(other.sum().item()),
                    "supported": int(supported.sum().item()),
                },
                "per_row_results": row_results,
                "invalid_env_examples": [
                    {
                        "env_id": int(env_id),
                        "assigned_row": int(assigned_rows[env_id].item()),
                        "sensor": _sensor_snapshot(base, int(env_id), head_cfg),
                        "contacts": _contact_snapshot(base, int(env_id)),
                    }
                    for env_id in bad_ids[:16].tolist()
                ],
            }
            homogeneous_results = []
            reference_supported_mask = None
            origins = base.scene.env_origins
            for candidate_index, candidate in enumerate(candidates):
                replay_qpos = torch.as_tensor(
                    candidate["qpos"],
                    dtype=base.sim.data.qpos.dtype,
                    device=base.device,
                ).expand(num_envs, -1).clone()
                replay_qpos[:, :3] += origins
                replay_qvel = torch.as_tensor(
                    candidate["qvel"],
                    dtype=base.sim.data.qvel.dtype,
                    device=base.device,
                ).expand(num_envs, -1) * velocity_scale
                base.sim.data.qpos[:] = replay_qpos
                base.sim.data.qvel[:] = replay_qvel
                _forward_and_refresh_sensors(base)
                homogeneous_supported, _, _, _ = mdp._headstand_state(
                    base, head_cfg
                )
                homogeneous_top = mdp._sensor_any_contact(
                    base, "headstand_top_contact"
                )
                homogeneous_other = mdp._sensor_any_contact(
                    base, "headstand_other_contact"
                )
                if homogeneous_top is None or homogeneous_other is None:
                    raise RuntimeError("Required headstand contact sensors are missing")
                supported_mask = homogeneous_supported.detach().cpu().numpy()
                if reference_supported_mask is None:
                    reference_supported_mask = supported_mask.copy()
                mask_difference = int(
                    np.count_nonzero(supported_mask != reference_supported_mask)
                )
                homogeneous_results.append(
                    {
                        "row_index": candidate["row_index"],
                        "supported": int(homogeneous_supported.sum().item()),
                        "top_contact": int(homogeneous_top.sum().item()),
                        "other_contact": int(homogeneous_other.sum().item()),
                        "same_supported_env_mask_as_first_row": (
                            mask_difference == 0
                        ),
                        "mask_difference_count": mask_difference,
                    }
                )
                if candidate_index == 0:
                    model_context = {}
                    for name in (
                        "dof_frictionloss",
                        "dof_invweight0",
                        "body_invweight0",
                        "body_subtreemass",
                        "body_ipos",
                    ):
                        values = np.asarray(
                            getattr(base.sim.wp_model, name).numpy()
                        )
                        if values.ndim > 0 and values.shape[0] == num_envs:
                            model_context[name] = (
                                values.reshape(num_envs, -1).mean(axis=1).tolist()
                            )
                    shared_origin_qpos = torch.as_tensor(
                        candidate["qpos"],
                        dtype=base.sim.data.qpos.dtype,
                        device=base.device,
                    ).expand(num_envs, -1).clone()
                    shared_origin_qpos[:, :3] += origins[0]
                    base.sim.data.qpos[:] = shared_origin_qpos
                    _forward_and_refresh_sensors(base)
                    shared_origin_supported, _, _, _ = mdp._headstand_state(
                        base, head_cfg
                    )
                    report["first_candidate_shared_origin"] = {
                        "supported": int(shared_origin_supported.sum().item()),
                        "supported_envs": (
                            shared_origin_supported.nonzero().flatten().cpu().tolist()
                        ),
                        "model_context_by_env": model_context,
                    }
                    reference_envs = homogeneous_supported.nonzero().flatten()
                    report["first_candidate_raw_contacts"] = {
                        str(env_id): _contact_snapshot(base, env_id)
                        for env_id in sorted(
                            {
                                0,
                                int(reference_envs[0].item())
                                if len(reference_envs)
                                else 0,
                            }
                        )
                    }
                    report["first_candidate_sensor_snapshots"] = {
                        str(env_id): _sensor_snapshot(base, env_id, head_cfg)
                        for env_id in sorted(
                            {
                                0,
                                int(reference_envs[0].item())
                                if len(reference_envs)
                                else 0,
                            }
                        )
                    }
            report["homogeneous_row_results_same_models"] = homogeneous_results
            report["homogeneous_reference_supported_envs"] = (
                np.flatnonzero(reference_supported_mask).tolist()
                if reference_supported_mask is not None
                else []
            )
            return report
        finally:
            base.close()


def audit(
    dataset_path: Path,
    num_envs: int,
    seed: int,
    source_env: int,
    target_env: int,
    output: Path | None,
) -> None:
    if source_env == target_env or not (
        0 <= source_env < num_envs and 0 <= target_env < num_envs
    ):
        raise ValueError("source and target env IDs must be distinct valid slots")
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Replay dataset not found: {dataset_path}")

    metadata, dataset_row = _read_dataset_row(dataset_path, source_env)
    checkpoint = Path(metadata["checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Source checkpoint not found: {checkpoint}")

    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = num_envs
    cfg.curriculum.clear()
    cfg.seed = seed
    cfg.events["reset_stand_to_headstand"].params.update(
        standing_prob=1.0,
        transition_prob=0.0,
        target_prob=0.0,
        tilt_noise_deg=2.0,
        joint_noise=0.03,
        height_noise=0.001,
        transition_omega_range=(0.0, 0.0),
    )
    recovery_params = load_env_cfg(
        "Mjlab-HeadstandRecovery-Flat-MicroDuck"
    ).events["reset_stand_to_headstand_replay"].params
    stage_candidates = _read_stage_candidates(dataset_path, recovery_params)

    agent_cfg = load_rl_cfg(TASK)
    base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(TASK)
    if runner_cls is None:
        raise RuntimeError(f"No runner registered for {TASK}")
    runner = runner_cls(env, asdict(agent_cfg), log_dir=None, device="cuda:0")
    runner.load(
        str(checkpoint),
        load_cfg={
            "actor": True,
            "critic": False,
            "optimizer": False,
            "iteration": False,
            "rnd": False,
        },
        map_location="cuda:0",
    )
    policy = runner.get_inference_policy(device="cuda:0")
    head_cfg = SceneEntityCfg("robot", body_names=("jaw_soft",))
    head_cfg.resolve(base.scene)
    report: dict = {
        "dataset": str(dataset_path),
        "checkpoint": str(checkpoint),
        "source_env": source_env,
        "target_env": target_env,
        "seed": seed,
        "num_envs": num_envs,
        "dataset_row": {
            "supported": bool(dataset_row["supported"]),
            "other_contact": bool(dataset_row["other_contact"]),
        },
        "stages": {},
    }

    try:
        obs, _ = env.reset()
        captured = False
        for step in range(base.max_episode_length):
            with torch.inference_mode():
                action = policy(obs)
            obs, _, dones, _ = env.step(action)
            supported, _, _, _ = mdp._headstand_state(base, head_cfg)
            if bool(supported[source_env].item()):
                captured = True
                break
            if dones[source_env] and step + 1 < base.max_episode_length:
                raise RuntimeError("Source environment terminated before capture")
        if not captured:
            raise RuntimeError(
                f"Source env {source_env} did not reach exclusive head support"
            )

        source_qpos = base.sim.data.qpos[source_env].clone()
        source_qvel = base.sim.data.qvel[source_env].clone()
        report["capture_step"] = step + 1
        report["source_live"] = _sensor_snapshot(base, source_env, head_cfg)

        _forward_and_refresh_sensors(base)
        report["source_reforward"] = _sensor_snapshot(base, source_env, head_cfg)
        report["source_contacts"] = _contact_snapshot(base, source_env)
        source_origin = base.scene.env_origins[source_env]
        saved_qpos = source_qpos.clone()
        saved_qpos[:3] -= source_origin
        report["dataset_comparison"] = {
            "qpos_max_abs_delta": float(
                (saved_qpos - torch.as_tensor(dataset_row["qpos"], device=base.device)).abs().max().item()
            ),
            "qvel_max_abs_delta": float(
                (source_qvel - torch.as_tensor(dataset_row["qvel"], device=base.device)).abs().max().item()
            ),
        }
        report["dataset_row_index"] = int(dataset_row["row_index"])

        velocity_scale = recovery_params["velocity_scale"]

        base.sim.data.qpos[source_env] = source_qpos
        base.sim.data.qvel[source_env] = source_qvel
        _forward_and_refresh_sensors(base)
        report["same_slot_exact"] = _sensor_snapshot(base, source_env, head_cfg)
        report["same_slot_contacts"] = _contact_snapshot(base, source_env)

        base.sim.data.qvel[source_env] = source_qvel * velocity_scale
        _forward_and_refresh_sensors(base)
        report["same_slot_recovery_velocity_scale"] = {
            "scale": velocity_scale,
            "sensor": _sensor_snapshot(base, source_env, head_cfg),
            "contacts": _contact_snapshot(base, source_env),
        }

        target_qpos = source_qpos.clone()
        target_qpos[:3] += (
            base.scene.env_origins[target_env] - source_origin
        )
        base.sim.data.qpos[target_env] = target_qpos
        base.sim.data.qvel[target_env] = source_qvel
        _forward_and_refresh_sensors(base)
        report["cross_slot_exact"] = _sensor_snapshot(base, target_env, head_cfg)
        report["cross_slot_contacts"] = _contact_snapshot(base, target_env)
        report["cross_slot_model_fields"] = _model_snapshot(
            base, (source_env, target_env)
        )

        base.sim.data.qvel[target_env] = source_qvel * velocity_scale
        _forward_and_refresh_sensors(base)
        report["cross_slot_recovery_velocity_scale"] = {
            "scale": velocity_scale,
            "sensor": _sensor_snapshot(base, target_env, head_cfg),
            "contacts": _contact_snapshot(base, target_env),
        }

        dataset_qpos = torch.as_tensor(
            dataset_row["qpos"], dtype=source_qpos.dtype, device=base.device
        ).clone()
        dataset_qpos[:3] += source_origin
        dataset_qvel = torch.as_tensor(
            dataset_row["qvel"], dtype=source_qvel.dtype, device=base.device
        )
        base.sim.data.qpos[source_env] = dataset_qpos
        base.sim.data.qvel[source_env] = dataset_qvel
        _forward_and_refresh_sensors(base)
        report["dataset_row_same_slot_exact"] = {
            "sensor": _sensor_snapshot(base, source_env, head_cfg),
            "contacts": _contact_snapshot(base, source_env),
        }
        base.sim.data.qvel[source_env] = dataset_qvel * velocity_scale
        _forward_and_refresh_sensors(base)
        report["dataset_row_same_slot_recovery_velocity_scale"] = {
            "scale": velocity_scale,
            "sensor": _sensor_snapshot(base, source_env, head_cfg),
            "contacts": _contact_snapshot(base, source_env),
        }

        dataset_target_qpos = torch.as_tensor(
            dataset_row["qpos"], dtype=source_qpos.dtype, device=base.device
        ).clone()
        dataset_target_qpos[:3] += base.scene.env_origins[target_env]
        base.sim.data.qpos[target_env] = dataset_target_qpos
        base.sim.data.qvel[target_env] = dataset_qvel
        _forward_and_refresh_sensors(base)
        report["dataset_row_cross_slot_exact"] = {
            "sensor": _sensor_snapshot(base, target_env, head_cfg),
            "contacts": _contact_snapshot(base, target_env),
        }
        base.sim.data.qvel[target_env] = dataset_qvel * velocity_scale
        _forward_and_refresh_sensors(base)
        report["dataset_row_cross_slot_recovery_velocity_scale"] = {
            "scale": velocity_scale,
            "sensor": _sensor_snapshot(base, target_env, head_cfg),
            "contacts": _contact_snapshot(base, target_env),
        }
    finally:
        env.close()

    report["actual_recovery_reset"] = _audit_actual_recovery_reset(
        dataset_row,
        stage_candidates,
        recovery_params["velocity_scale"],
        seed,
        num_envs,
    )
    report["mixed_candidate_actual_reset"] = _audit_mixed_candidate_reset(
        stage_candidates,
        recovery_params["velocity_scale"],
        seed,
        num_envs,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n")
        print(f"audit_report={output}")
    print(rendered)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-env", type=int, default=0)
    parser.add_argument("--target-env", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/headstand/headplant_replay_audit.json"),
    )
    args = parser.parse_args()
    audit(
        args.dataset.resolve(),
        args.num_envs,
        args.seed,
        args.source_env,
        args.target_env,
        args.output.resolve() if args.output else None,
    )


if __name__ == "__main__":
    main()

"""Test whether a candidate Microduck headstand holds in CPU MuJoCo."""

import argparse
import math
from pathlib import Path

import numpy as np

from mjlab_microduck.robot.headstand_pose import HEAD_TOP_AXIS, POSES, joint_targets

DEFAULT_SCENE = (
    Path(__file__).resolve().parents[1] / "src/mjlab_microduck/robot/microduck/scene.xml"
)
SETTLE_SECONDS = 3.0
HOLD_SECONDS = 1.0
CONTROL_PERIOD = 0.02


def place_pose(mj, model, data, targets, pitch_deg, roll_deg, joint_noise, collision_meshes):
    """Set a floating-base pose and place its lowest collision vertex above the floor."""
    mj.mj_resetDataKeyframe(model, data, model.key("STAND").id)
    free_qpos = model.joint("trunk_base_freejoint").qposadr[0]
    joints = model.actuator_trnid[:, 0]
    qpos = model.jnt_qposadr[joints]
    limits = model.jnt_range[joints]
    data.qpos[qpos] = np.clip(targets + joint_noise, limits[:, 0], limits[:, 1])
    data.ctrl[:] = targets

    pitch = math.radians(pitch_deg) / 2
    roll = math.radians(roll_deg) / 2
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    data.qpos[free_qpos + 3:free_qpos + 7] = (cp * cr, cp * sr, sp * cr, -sp * sr)
    mj.mj_forward(model, data)
    lowest_z = min(
        (vertices @ data.geom_xmat[geom_id].reshape(3, 3)[2]).min() + data.geom_xpos[geom_id, 2]
        for geom_id, vertices in collision_meshes.items()
    )
    data.qpos[free_qpos + 2] += 0.001 - lowest_z
    mj.mj_forward(model, data)
    return float(data.qpos[free_qpos + 2])


def measure_hold(mj, model, data, floor_id, head_top_id, trunk_id, head_id):
    """Measure loaded floor contacts, trunk angle, and the head-top axis."""
    supports = set()
    load = np.zeros(6)
    for i in range(data.ncon):
        contact = data.contact[i]
        if floor_id not in (contact.geom1, contact.geom2):
            continue
        mj.mj_contactForce(model, data, i, load)
        if load[0] > 1e-6:
            supports.add(contact.geom2 if contact.geom1 == floor_id else contact.geom1)

    trunk_up_z = float(data.xmat[trunk_id, 8])
    head_top_z = float(data.xmat[head_id, 6:9] @ HEAD_TOP_AXIS)
    angular_speed = np.linalg.norm(data.joint("trunk_base_freejoint").qvel[3:])
    holding = bool(
        supports == {head_top_id}
        and trunk_up_z <= -math.cos(math.radians(35))
        and head_top_z <= -math.cos(math.radians(30))
        and angular_speed <= 0.8
    )
    return holding, supports, trunk_up_z


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--pose", choices=POSES, default="headstand")
    parser.add_argument("--trials", type=int, default=10, help="One exact reset, then noisy resets.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be at least 1")

    import mujoco as mj

    model = mj.MjModel.from_xml_path(str(args.scene.resolve()))
    data = mj.MjData(model)
    floor = model.geom("floor").id
    trunk = model.body("trunk_base").id
    head = model.body("jaw_soft").id
    top_mesh = model.mesh("top_head_shell").id
    collision_meshes = {}
    for geom in range(model.ngeom):
        if model.geom_type[geom] != mj.mjtGeom.mjGEOM_MESH or not model.geom_contype[geom]:
            continue
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        collision_meshes[geom] = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
    (head_top,) = [geom for geom in collision_meshes if model.geom_dataid[geom] == top_mesh]

    pitch = POSES[args.pose][0]
    names = [model.actuator(i).name for i in range(model.nu)]
    pose_targets = joint_targets(dict(zip(names, model.key("STAND").ctrl, strict=True)), args.pose)
    targets = np.array([pose_targets[name] for name in names])

    rng = np.random.default_rng(args.seed)
    substeps = max(1, round(CONTROL_PERIOD / model.opt.timestep))
    sample_period = substeps * model.opt.timestep
    samples = math.ceil(SETTLE_SECONDS / sample_period)
    success_count = 0
    print(f"pose={args.pose}, XML position actuators, {samples * sample_period:.2f} s per trial")
    for trial in range(args.trials):
        pitch_noise, roll_noise = rng.uniform(-2.0, 2.0, 2) if trial else (0.0, 0.0)
        joint_noise = rng.uniform(-0.03, 0.03, model.nu) if trial else np.zeros(model.nu)
        height = place_pose(
            mj, model, data, targets, pitch + pitch_noise, roll_noise, joint_noise, collision_meshes,
        )
        streak = 0
        longest_streak = 0
        for _ in range(samples):
            mj.mj_step(model, data, nstep=substeps)
            mj.mj_forward(model, data)
            holding, supports, trunk_up_z = measure_hold(mj, model, data, floor, head_top, trunk, head)
            streak = streak + 1 if holding else 0
            longest_streak = max(longest_streak, streak)
        hold_time = longest_streak * sample_period
        passed = hold_time >= HOLD_SECONDS
        success_count += passed
        support_labels = [
            model.mesh(model.geom_dataid[g]).name if g in collision_meshes else model.geom(g).name
            for g in sorted(supports)
        ]
        print(
            f"trial={trial:02d} z0={height:.3f} m trunk_up_z={trunk_up_z:+.3f} "
            f"support={'+'.join(support_labels) or 'none'} longest_hold={hold_time:.2f} s "
            f"{'PASS' if passed else 'FAIL'}"
        )
    print(f"passed {success_count}/{args.trials}")


if __name__ == "__main__":
    main()

"""Look for sagittal head + feet poses at unloading. Geometry only, no dynamics."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import differential_evolution
from scipy.spatial import ConvexHull

from mjlab_microduck.robot.headstand_pose import HEAD_TOP_AXIS


def check(folder):
    m = mj.MjModel.from_binary_path(str(folder / "model.mjb"))
    d = mj.MjData(m)
    root = m.body("robot/trunk_base").id
    head = m.body("robot/jaw_soft").id
    names = ["headstand_top_collision", "left_foot_collision", "right_foot_collision"]
    geoms = [m.geom("robot/" + name).id for name in names]
    geoms.extend(i for i in range(m.ngeom) if "headstand_other" in m.geom(i).name)
    meshes = []
    for g in geoms:
        mesh = m.geom_dataid[g]
        start = m.mesh_vertadr[mesh]
        v = m.mesh_vert[start : start + m.mesh_vertnum[mesh]].astype(float)
        meshes.append(v[ConvexHull(v).vertices])
    names = [
        "left_hip_roll",
        "left_hip_pitch",
        "left_knee",
        "left_ankle",
        "neck_pitch",
        "head_pitch",
    ]
    joints = [m.joint("robot/" + name).id for name in names]
    right = [m.joint("robot/" + name.replace("left", "right")).id for name in names[:4]]
    bounds = [(np.deg2rad(110), np.deg2rad(200)), *m.jnt_range[joints]]

    def metrics(p):
        d.qpos[3:7] = (np.cos(p[0] / 2), 0, np.sin(p[0] / 2), 0)
        d.qpos[m.jnt_qposadr[joints]] = p[1:]
        d.qpos[m.jnt_qposadr[right]] = -p[1:5]
        mj.mj_fwdPosition(m, d)
        h = np.array(
            [
                (v @ d.geom_xmat[g, 6:]).min() + d.geom_xpos[g, 2]
                for g, v in zip(geoms, meshes)
            ]
        )
        v = meshes[0] @ d.geom_xmat[geoms[0]].reshape(3, 3).T + d.geom_xpos[geoms[0]]
        point = v[v[:, 2] <= h[0] + 0.0002].mean(0)
        gap = np.linalg.norm((d.subtree_com[root] - point)[:2])
        return np.array(
            [
                *(h[1:3] - h[0]),
                h[3:].min() - h[0],
                gap,
                -d.xmat[head, 6:] @ HEAD_TOP_AXIS,
                -np.cos(p[0]),
            ]
        )

    def objective(p):
        left, right, clearance, gap, align, inv = metrics(p)
        return (
            abs(left) + abs(right) + max(0.002 - clearance, 0) + gap
        ) * 1000 + 100 * (max(0.866 - align, 0) + max(0.819 - inv, 0))

    for seed in range(3):
        result = differential_evolution(
            objective, bounds, seed=seed, popsize=8, maxiter=90, polish=False
        )
        print(
            seed,
            "angles",
            result.x.round(4),
            "feet clearance gap alignment inversion",
            metrics(result.x).round(5),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    check(parser.parse_args().folder)

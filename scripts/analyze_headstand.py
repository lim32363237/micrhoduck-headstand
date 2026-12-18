"""Analyze search_headstand traces with nominal MuJoCo inertias. Run with MUJOCO_GL=egl."""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def analyze(folder, video_enabled, run, index):
    data = np.load(folder / f"run{run}.npz")
    frames, first = data["frames"], data["first"]
    model = mj.MjModel.from_binary_path(str(folder / "model.mjb"))
    d = mj.MjData(model)
    root = model.body("robot/trunk_base").id
    top = model.geom("robot/headstand_top_collision").id
    floor = model.geom("terrain").id
    mass = model.body_subtreemass[root]

    def pose(f):
        d.qpos[:] = f[:21]
        d.qvel[:] = f[21:41]
        mj.mj_forward(model, d)
        mj.mj_subtreeVel(model, d)
        contacts = [c for c in d.contact if floor in c.geom]
        points = [c.pos.copy() for c in contacts if top in c.geom]
        return d.subtree_com[root], d.subtree_linvel[root], points, contacts

    feet = np.linalg.norm(frames[:, :, 69:75].reshape(*frames.shape[:2], 2, 3), axis=-1)
    loaded = np.linalg.norm(frames[:, :, 75:78], axis=-1) > 0.25
    valid = np.where((first >= 16) & (first <= len(frames) - 15))[0]
    if not len(valid):
        raise ValueError("No complete windows in this trace")
    q = frames[first[valid] - 1, valid, 3:7]
    w, x, y, z = q.T
    side = np.abs(2 * (y * z + w * x))
    print("lateral axis above 30 deg", sum(side > 0.5), "median", np.median(side))
    print(
        "usable", len(valid), "of", len(first), "delay_ms", np.unique(data["lag"]) * 5
    )
    table = []
    for i in valid:
        t = first[i] - 1
        planted = (feet[: t + 1, i] > 0.25).any(1)
        table.append(
            [
                (t - np.flatnonzero(planted)[-1]) * 20 if planted.any() else np.nan,
                (planted & loaded[: t + 1, i]).sum() * 20,
                (t - np.flatnonzero(loaded[: t + 1, i])[0]) * 20,
            ]
        )
    print("ms since last foot, shared load duration, since first head load (p10/50/90)")
    print(np.nanpercentile(table, [10, 50, 90], axis=0))
    print(
        "ms, feet N, head N, inv, alignment, speed, COM vx, vy, vz, abs torque max, x gap mm, Ly at contact, n contacts, other geoms"
    )
    for step in [-15, -10, -5, -2, -1, 0, 1, 3, 5, 10, 15]:
        rows, other = [], []
        for i in valid:
            t = first[i] - 1 + step
            f = frames[t, i]
            com, v, points, contacts = pose(f)
            x = ly = np.nan
            if points:
                delta = com - np.mean(points, axis=0)
                x = delta[0] * 1000
                ly = (d.subtree_angmom[root] + np.cross(delta, mass * v))[1]
            other.append(
                any(
                    "headstand_other" in model.geom(g).name
                    for c in contacts
                    for g in c.geom
                )
            )
            rows.append(
                [
                    feet[t, i].sum(),
                    np.linalg.norm(f[75:78]),
                    *f[79:82],
                    *v,
                    abs(f[55:69]).max(),
                    x,
                    ly,
                ]
            )
        a = np.array(rows)
        contact = np.isfinite(a[:, -1])
        med = np.median(a[:, :9], axis=0)
        extra = np.median(a[contact, 9:], axis=0) if contact.any() else [np.nan] * 2
        print(step * 20, np.round(np.r_[med, extra], 4), contact.sum(), sum(other))
    i = valid[np.argmin(abs(first[valid] - np.median(first[valid])))]
    if index is not None:
        i = index
    print("video env", i)
    if not video_enabled:
        return
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth, cam.elevation, cam.distance = 90, -9, 0.60
    # Standing benchmarks randomize yaw, so face the initial sagittal plane.
    w0, x0, y0, z0 = frames[0, i, 3:7]
    yaw = np.arctan2(2 * (w0 * z0 + x0 * y0), 1 - 2 * (y0 * y0 + z0 * z0))
    cam.azimuth += float(np.degrees(yaw))
    cam.lookat[:] = [*frames[first[i] - 1, i, :2], 0.112]
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    model.vis.quality.offsamples = 1
    model.vis.quality.shadowsize = 512
    with (
        mj.Renderer(model, height=480, width=848) as render,
        imageio.get_writer(
            folder / f"run{run}_env{i}.mp4", fps=10, macro_block_size=16
        ) as video,
    ):
        for t, f in enumerate(frames[:, i]):
            com, v, points, _ = pose(f)
            render.update_scene(d, camera=cam)
            scene = render.scene

            def line(a, b, color, scene=scene):
                g = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(
                    g,
                    mj.mjtGeom.mjGEOM_CAPSULE,
                    np.zeros(3),
                    np.zeros(3),
                    np.eye(3).flatten(),
                    np.array(color, dtype=np.float32),
                )
                mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, 0.002, a, b)
                scene.ngeom += 1

            line(com, com * [1, 1, 0], [0.1, 1, 0.5, 1])
            line(com, com + 0.08 * v, [1, 0.65, 0.1, 1])
            for point in points:
                line(point, point + [0, 0, 0.022], [1, 0.1, 0.2, 1])
            img = Image.fromarray(render.render())
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, 0, 848, 62), fill="#101827")
            draw.text(
                (14, 6),
                f"ENTRY  /  0.2x     {(t + 1 - first[i]) * 20:+5d} ms      Feet {feet[t, i].sum():5.1f} N     Head {np.linalg.norm(f[75:78]):5.1f} N     Speed {f[81]:4.1f} rad/s",
                font=font,
            )
            draw.text(
                (14, 33),
                f"Green: COM    Orange: velocity    Red: shell contact      Inversion {f[79]:.2f}    Alignment {f[80]:.2f}",
                font=font,
            )
            video.append_data(np.asarray(img))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--run", type=int, default=-2)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    analyze(args.folder, args.video, args.run, args.index)

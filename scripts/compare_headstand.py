"""Render representative successful and failed rollouts of the same benchmark actor."""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def render(folder):
    data = np.load(folder / "run0.npz")
    if len(data["models"]) != 1:
        raise ValueError("Use a single-actor benchmark")
    f = data["frames"]
    duration = data["longest"]
    force = np.linalg.norm(f[:, :, 75:78], axis=-1)
    good = (duration >= 100) & data["flat"]
    bad = duration < 100

    def median_id(mask):
        ids = np.flatnonzero(mask)
        peak = force[:, ids].max(0)
        return ids[np.argsort(peak)[len(ids) // 2]]

    ids = [median_id(good), median_id(bad)]
    print(
        "examples",
        ids,
        "longest",
        duration[ids],
        "peak N",
        force[:, ids].max(0),
        flush=True,
    )
    model = mj.MjModel.from_binary_path(str(folder / "model.mjb"))
    model.vis.quality.offsamples = 1
    model.vis.quality.shadowsize = 512
    d = mj.MjData(model)
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 19)
    cameras = []
    for i in ids:
        cam = mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        w, x, y, z = f[0, i, 3:7]
        cam.azimuth = 90 + np.degrees(
            np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        )
        cam.elevation = -10
        cam.distance = 0.59
        cam.lookat[:] = [*np.median(f[:60, i, :2], 0), 0.112]
        cameras.append(cam)
    with (
        mj.Renderer(model, height=352, width=528) as renderer,
        imageio.get_writer(
            folder / "comparison.mp4", fps=12.5, macro_block_size=16
        ) as writer,
    ):
        for t in range(0, len(f), 2):
            canvas = Image.new("RGB", (1056, 464), "#101a2b")
            draw = ImageDraw.Draw(canvas)
            for k, i in enumerate(ids):
                d.qpos[:] = f[t, i, :21]
                mj.mj_forward(model, d)
                renderer.update_scene(d, camera=cameras[k])
                start = k * 528
                canvas.paste(Image.fromarray(renderer.render()), (start, 54))
                color = ["#63e7bb", "#ffac75"][k]
                text = ["HOLD", "MISS"][k]
                draw.text(
                    (start + 18, 15),
                    f"{text}    /    best {duration[i] * 0.02:.2f} s",
                    font=title,
                    fill=color,
                )
                draw.text(
                    (start + 322, 17), f"{(t + 1) * 0.02:.2f} s    |    0.5x", font=font
                )
                draw.text(
                    (start + 18, 417),
                    f"Head {force[t, i]:4.1f} N      Speed {f[t, i, 81]:4.1f} rad/s      Strict {'YES' if f[t, i, 82] else 'NO'}",
                    font=font,
                )
                draw.rectangle((start + 16, 448, start + 511, 451), fill="#334259")
                draw.rectangle(
                    (start + 16, 448, start + 16 + 495 * (t + 1) / len(f), 451),
                    fill=color,
                )
            draw.line((528, 0, 528, 464), fill="#394c66", width=2)
            writer.append_data(np.asarray(canvas))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)

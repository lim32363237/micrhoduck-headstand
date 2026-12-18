"""Check trajectory alignment and exclude lateral rolls and incidental floor contacts."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np


def filter_demos(folder: Path):
    model = mj.MjModel.from_binary_path(str(folder / "model.mjb"))
    data = mj.MjData(model)
    floor = model.geom("terrain").id
    other = {i for i in range(model.ngeom) if "headstand_other" in model.geom(i).name}
    with np.load(folder / "success.npz") as archive:
        arrays = dict(archive)
    frames = arrays["frames"]
    obs = arrays["actor_obs"]
    if frames.shape[2] != 83 or obs.shape[2] != 61:
        raise ValueError("Unexpected trace dimensions")
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Non-finite demonstration")
    np.testing.assert_array_equal(obs[1:, :, 34:48], frames[:-1, :, 41:55])
    np.testing.assert_allclose(
        arrays["history"][:, :, -1], frames[:, :, 41:55], atol=2e-7
    )
    w, x, y, z = np.moveaxis(frames[:, :, 3:7], -1, 0)
    lateral = np.abs(2 * (w * x + y * z))
    keep = (arrays["group"] == 2) & (lateral.max(0) <= 0.5)
    print("group 2", sum(arrays["group"] == 2), "within 30 deg", keep.sum())
    for i in np.flatnonzero(keep):
        strict = frames[:, i, -1].astype(bool)
        if not np.lib.stride_tricks.sliding_window_view(strict, 100).all(1).any():
            raise ValueError("Missing continuous strict hold")
        for f in frames[:, i]:
            data.qpos[:] = f[:21]
            mj.mj_fwdPosition(model, data)
            if any(
                floor in c.geom and any(g in other for g in c.geom)
                for c in data.contact
            ):
                keep[i] = False
                break
    print("passed nominal contact screen", keep.sum())
    if not keep.any():
        raise ValueError("No demonstrations passed")
    np.savez_compressed(
        folder / "screened.npz",
        source_index=np.flatnonzero(keep),
        **{k: (v[:, keep] if v.ndim > 1 else v[keep]) for k, v in arrays.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    filter_demos(parser.parse_args().folder)

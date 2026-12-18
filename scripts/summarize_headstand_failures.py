"""Summarize when standing rollouts miss the two-second strict hold."""

import argparse
from pathlib import Path

import numpy as np


def summarize(path: Path) -> None:
    with np.load(path) as archive:
        frames = archive["frames"]
        longest = archive["longest"]
        labels = archive["models"]
    if frames.shape[1] % len(labels):
        raise ValueError("Expected an equal number of trials per actor")

    per_actor = frames.shape[1] // len(labels)
    for index, label in enumerate(labels):
        trials = slice(index * per_actor, (index + 1) * per_actor)
        support, inverted, head_down = np.moveaxis(frames[:, trials, 78:81], -1, 0)
        aligned = (
            support.astype(bool)
            & (inverted >= np.cos(np.deg2rad(35)))
            & (head_down >= np.cos(np.deg2rad(30)))
        ).any(0)
        holds = longest[trials]
        outcomes = {
            "never_aligned": ~aligned,
            "aligned_never_strict": aligned & (holds == 0),
            "strict_under_half_second": (holds > 0) & (holds < 25),
            "strict_half_to_two_seconds": (holds >= 25) & (holds < 100),
            "strict_at_least_two_seconds": holds >= 100,
        }
        print(label, per_actor, *(f"{k}={v.sum()}" for k, v in outcomes.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    summarize(parser.parse_args().archive)

#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode=${1:-smoke}
num_envs=${2:-2048}
iterations=${3:-1500}
task=Mjlab-Headstand-Flat-MicroDuck

if [[ "$mode" != smoke && "$mode" != train ]] || (( $# > 3 )); then
    echo "Usage: bash scripts/train_headstand.sh [smoke | train [num_envs] [iterations]]" >&2
    exit 2
fi
if [[ ! "$num_envs" =~ ^[1-9][0-9]*$ || ! "$iterations" =~ ^[1-9][0-9]*$ ]]; then
    echo "num_envs and iterations must be positive integers." >&2
    exit 2
fi
if [[ "$(uname -s)" != Linux ]]; then
    echo "Run this training launcher on a Linux host with an NVIDIA CUDA GPU." >&2
    exit 1
fi

uv sync --locked --python 3.12
uv run --no-sync python - "$task" <<'PY'
import sys

import torch
import warp as wp

if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot use a CUDA GPU. Check the NVIDIA driver and GPU access.")
torch.ones(1, device="cuda:0").add_(1).item()
wp.init()
if not wp.is_cuda_available():
    raise SystemExit("MuJoCo Warp cannot use a CUDA GPU. Check the NVIDIA driver and GPU access.")
gpu = torch.cuda.get_device_properties(0)
print(f"CUDA {torch.version.cuda}, {gpu.name}, {gpu.total_memory / 2**30:.1f} GiB VRAM")

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

cfg = load_env_cfg(sys.argv[1])
cfg.scene.num_envs = 8
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
try:
    obs, _ = env.reset(seed=42)
    assert obs["actor"].shape == (8, 61)
    assert torch.isfinite(obs["actor"]).all() and torch.isfinite(obs["critic"]).all()
    assert env.action_manager.total_action_dim == 14
    actions = torch.zeros((8, 14), device="cuda:0")
    for _ in range(env.max_episode_length):
        obs, reward, terminated, truncated, info = env.step(actions)
        if terminated.any() or not all(torch.isfinite(x).all() for x in (obs["actor"], obs["critic"], reward)):
            raise SystemExit("The BAM headstand probe hit a nonfinite state or termination.")
    hold = info["log"]["Episode_Metrics/headstand_longest_hold_s"]
    if not torch.isfinite(hold) or hold.item() <= 0.0:
        raise SystemExit("The BAM zero-action baseline never reached the strict headstand gate.")
    print(f"BAM zero-action baseline: {hold.item():.3f} s mean longest hold across eight resets")
finally:
    env.close()
PY

smoke_name="headstand_smoke_$(date +%s)_$$"
uv run --no-sync train "$task" \
    --env.scene.num-envs 64 --agent.max-iterations 5 --agent.save-interval 5 \
    --agent.run-name "$smoke_name" --agent.logger tensorboard --enable-nan-guard True

uv run --no-sync python - "$smoke_name" <<'PY'
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

root = Path("logs/rsl_rl/microduck_headstand")
runs = list(root.glob(f"*_{sys.argv[1]}"))
if len(runs) != 1:
    raise SystemExit(f"Expected one smoke-test run, found {len(runs)}")
run = runs[0]
if not list(run.glob("model_*.pt")):
    raise SystemExit(f"No checkpoint found in {run}")
policy = ort.InferenceSession(str(run / f"{run.name}.onnx"), providers=["CPUExecutionProvider"])
(obs,) = policy.get_inputs()
if obs.shape[-1] != 61:
    raise SystemExit(f"Expected 61 actor inputs, got {obs.shape}")
(actions,) = policy.run(None, {obs.name: np.zeros((1, 61), dtype=np.float32)})
if actions.shape != (1, 14) or not np.isfinite(actions).all():
    raise SystemExit(f"Invalid smoke-test action output: {actions}")
print(f"Smoke-test checkpoint and 61→14 ONNX verified in {run}")
PY

if [[ "$mode" == train ]]; then
    uv run --no-sync train "$task" \
        --env.scene.num-envs "$num_envs" --agent.max-iterations "$iterations" \
        --agent.logger tensorboard --enable-nan-guard True
fi

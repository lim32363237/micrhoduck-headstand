#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode=${1:-smoke}
num_envs=${2:-2048}
iterations=${3:-4000}
source_checkpoint=${HEADSTAND_EXPERT_CHECKPOINT:-${4:-}}
task=Mjlab-StandToHeadstand-Flat-MicroDuck
seed_dir=logs/rsl_rl/microduck_stand_to_headstand/seed
seed_name=headstand_expert_home_actions.pt

if [[ "$mode" != smoke && "$mode" != learnability && "$mode" != train ]] || (( $# > 4 )); then
  echo "Usage: bash scripts/train_stand_to_headstand.sh MODE [num_envs] [iterations] HEADSTAND_EXPERT_CHECKPOINT" >&2
  echo "  MODE: smoke | learnability | train" >&2
  echo "  Alternatively export HEADSTAND_EXPERT_CHECKPOINT=/path/to/model.pt" >&2
  exit 2
fi
if [[ -z "$source_checkpoint" || ! -f "$source_checkpoint" ]]; then
  echo "A trained fixed-headstand checkpoint is required for warm start." >&2
  echo "Pass it as argument 4 or set HEADSTAND_EXPERT_CHECKPOINT." >&2
  exit 2
fi
if [[ ! "$num_envs" =~ ^[1-9][0-9]*$ || ! "$iterations" =~ ^[1-9][0-9]*$ ]]; then
  echo "num_envs and iterations must be positive integers." >&2
  exit 2
fi

uv sync --locked --python 3.12
uv run --no-sync python scripts/convert_headstand_checkpoint.py \
  "$source_checkpoint" "$seed_dir/$seed_name"

smoke_name="stand_to_headstand_smoke_$(date +%s)_$$"
MICRODUCK_WARM_START=1 uv run --no-sync train "$task" \
  --env.scene.num-envs 64 \
  --agent.max-iterations 5 \
  --agent.save-interval 5 \
  --agent.run-name "$smoke_name" \
  --agent.logger tensorboard \
  --agent.resume True \
  --agent.load-run seed \
  --agent.load-checkpoint "$seed_name" \
  --enable-nan-guard True

uv run --no-sync python - "$smoke_name" <<'PY'
from pathlib import Path
import sys
import numpy as np
import onnxruntime as ort

root = Path("logs/rsl_rl/microduck_stand_to_headstand")
runs = list(root.glob(f"*_{sys.argv[1]}"))
if len(runs) != 1:
    raise SystemExit(f"Expected one smoke run, found {len(runs)}")
run = runs[0]
if not list(run.glob("model_*.pt")):
    raise SystemExit(f"No checkpoint found in {run}")
onnx = run / f"{run.name}.onnx"
session = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
(obs,) = session.get_inputs()
(actions,) = session.run(None, {obs.name: np.zeros((1, 61), dtype=np.float32)})
if obs.shape[-1] != 61 or actions.shape != (1, 14) or not np.isfinite(actions).all():
    raise SystemExit(f"Invalid ONNX contract: obs={obs.shape}, actions={actions}")
print(f"Smoke checkpoint and 61→14 ONNX verified in {run}")
PY

if [[ "$mode" == learnability ]]; then
  num_envs=${2:-512}
  iterations=${3:-250}
elif [[ "$mode" == train ]]; then
  :
else
  exit 0
fi

MICRODUCK_WARM_START=1 uv run --no-sync train "$task" \
  --env.scene.num-envs "$num_envs" \
  --agent.max-iterations "$iterations" \
  --agent.logger tensorboard \
  --agent.resume True \
  --agent.load-run seed \
  --agent.load-checkpoint "$seed_name" \
  --enable-nan-guard True

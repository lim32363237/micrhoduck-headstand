#!/usr/bin/env bash
# Run from the checkout root after uv sync --locked.
set -euo pipefail
export OMP_NUM_THREADS=2
sha256sum -c SHA256SUMS
out=$(mktemp -d logs/replay-v8.XXXXXX)
echo "Output: $out"
run() { uv run --no-sync python "scripts/$1.py" "${@:2}"; }
search() { run optimize_headstand_bias "$@"; }
demo=logs/diagnosis/demos/screened.npz
entry=logs/rsl_rl/microduck_stand_to_headstand/2026-12-15_21-07-04_sth_quality_frontier_trial/model_1800.pt
expert=logs/rsl_rl/microduck_headstand/2026-12-15_13-06-39_headstand_hold/model_1499.pt
v7=logs/clone/combined7.pt
v8=logs/clone/tilt8/model_7.pt
mode=${1:-eval}
case "$mode" in
  demos|train|last|eval) ;;
  *) echo "Expected demos, train, last or eval" >&2; exit 2 ;;
esac
if [[ $mode == demos ]]; then
  run search_headstand "$entry" "$expert" --early --validate docs/headstand_entry_blocks.json \
    --population 1024 --seed 8675 --out "$out/demos"
  run filter_headstand_demos "$out/demos"
  demo=$out/demos/screened.npz
fi
if [[ $mode == demos || $mode == train ]]; then
  run clone_headstand "$entry" --data "$demo" --out "$out/bc"
  search "$out/bc/warm_2000.pt" "$out/v1"
  search "$out/v1/model_7.pt" "$out/v2" --seed 4831
  search "$out/v2/model_7.pt" "$out/v3" --seed 6021
  search "$out/v3/model_3.pt" "$out/v4" --seed 7601 --gains
  search "$out/v4/model_7.pt" "$out/v5" --seed 18832 --gains --peak-weight 0.01 --repeats 96
  search "$out/v5/model_7.pt" "$out/v6" --seed 50267 --gains --peak-weight 0.01
  search "$out/v6/model_7.pt" "$out/gain" --seed 8806 --gains --peak-weight 0.01
  search "$out/v6/model_7.pt" "$out/tilt" --seed 8806 --tilt "$demo" --peak-weight 0.01
  v7=$out/combined7.pt
  uv run --no-sync python - "$out" <<'PY'
import sys
from pathlib import Path
import torch

root = Path(sys.argv[1])
def read_actor(run):
    return torch.load(root / run / "model_7.pt", weights_only=False, map_location="cpu")

state = read_actor("tilt")
actor = state["actor_state_dict"]
post = read_actor("gain")["infos"]["bias_search"]
gain = torch.tensor(post["gain"])
actor["mlp.6.weight"] *= gain[:, None]
actor["mlp.6.bias"] = gain * actor["mlp.6.bias"] + torch.tensor(post["delta"])
state["infos"]["post_gain"] = post
torch.save(state, root / "combined7.pt")
PY
fi
if [[ $mode != eval ]]; then
  search "$v7" "$out/tilt8" --seed 78312 --tilt "$demo" --peak-weight 0.01
  v8=$out/tilt8/model_7.pt
fi
run benchmark_headstand "$v7" "$v8" --seed 96731 --num-envs 3072 --steps 300 --zero-commands | tee "$out/results.txt"
run export Mjlab-StandToHeadstand-Flat-MicroDuck --checkpoint-file "$v8" --onnx-file "$out/policy.onnx" --num-envs 1

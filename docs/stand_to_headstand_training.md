# Stand-to-headstand training

`Mjlab-StandToHeadstand-Flat-MicroDuck` is an experimental episodic task: start
from the normal two-foot HOME pose, enter a sagittal headstand, release every
contact except the frictional top-of-head collider, and hold the inverted pose.
It is intentionally separate from `Mjlab-Headstand-Flat-MicroDuck`, the
near-target hold expert.

## Current status (2026-12-15)

The transition is **not deployment-ready**. Deterministic BAM evaluation of the
best investigated checkpoints shows that the policy reliably learns:

1. normal standing start;
2. supported sagittal forward rotation;
3. exclusive top-of-head contact in about 1.0 s.

The remaining failure is the last few degrees and braking. On 256 randomized
standing starts, `model_1700.pt` from the local research run reached top-only
contact 256/256 times and completed the supported rotation frontier 256/256
times, but its mean maximum inversion score was about 0.759 versus the strict
threshold `cos(35°) ≈ 0.819`. Median minimum angular speed during top-only
contact was about 1.63 rad/s, above the strict 0.8 rad/s gate. It therefore had
0/256 full successes.

The same policy retained strong endpoint competence from goal resets: 246/256
rollouts held for at least 2 s; mean longest strict hold was about 5.42 s in a
6 s episode. This isolates the missing skill to transition→settling rather than
headstand balance itself.

Training checkpoints and logs are deliberately excluded from Git. Metrics above
are evidence, not shipped artifacts.

## Design

- Actor observation remains the shared 61D contract; action remains 14D.
- Actions use the deployment convention `q_target = HOME + action`, scale 1,
  clipped to ±1.
- Reverse resets use a collision-clear, non-monotonic root-height envelope.
  Linear root-height interpolation penetrates the floor by more than 2 cm.
- The curriculum keeps target and intermediate resets while lowering the
  intermediate frontier toward 5% progress before increasing standing starts.
- Progress is a support-gated, sagittal, monotonic max frontier. Camping,
  backtracking, shoulder rolls, and airborne flips cannot repay it.
- A bounded forward-rate bootstrap operates only before 45°.
- The endpoint uses broad last-mile alignment/settling shaping plus a
  fixed-total strict-hold frontier. Full success is a metric, not a jackpot.

Strict hold requires all of:

- top-of-head force loaded;
- no feet or other robot collider touching terrain;
- trunk inversion within 35° of fully inverted;
- head-top axis within 30° of downward;
- root angular speed ≤ 0.8 rad/s.

Full standing-start success additionally requires at least 160° of supported
sagittal progress and a 2 s uninterrupted strict hold.

## Training

First train the fixed-pose expert with
[train_headstand.sh](../scripts/train_headstand.sh). Then pass that checkpoint
explicitly; no machine-specific log path is assumed:

```bash
# Mandatory smoke: 64 environments × 5 iterations + 61→14 ONNX check
bash scripts/train_stand_to_headstand.sh smoke 2048 4000 \
  logs/rsl_rl/microduck_headstand/<RUN>/model_1499.pt

# Cheap learnability gate after smoke
bash scripts/train_stand_to_headstand.sh learnability 512 250 \
  logs/rsl_rl/microduck_headstand/<RUN>/model_1499.pt

# Longer experiment
bash scripts/train_stand_to_headstand.sh train 2048 4000 \
  logs/rsl_rl/microduck_headstand/<RUN>/model_1499.pt
```

The conversion in `convert_headstand_checkpoint.py` is only an approximate
warm-start coordinate change. The old expert clips raw actions before applying
its 0.4 scale; a final affine-layer conversion cannot reproduce that nonlinearity
exactly. Always retrain and evaluate the converted seed under the new task.

## Evaluation

Force all episodes to normal standing starts:

```bash
uv run scripts/eval_stand_to_headstand.py \
  logs/rsl_rl/microduck_stand_to_headstand/<RUN>/model_<STEP>.pt \
  --num-envs 256
```

Report at least:

- hard success rate;
- progress fraction;
- first top-only contact time;
- maximum inversion score;
- minimum top-only angular speed;
- longest strict hold;
- finite-state count.

Aggregate mixed-reset reward is not an acceptance metric. Render standing-only
rollouts and visually confirm the actual top collider touches, both feet leave,
the motion stays sagittal/supported, and the robot remains inverted.

## Exploration control

During one research run, policy std grew above 2 while actions were clipped to
±1, making sampled control nearly saturated and degrading endpoint practice.
The runner now starts at std 0.3 with entropy coefficient 0.001. For an existing
checkpoint, `reset_policy_std.py` resets std and its Adam moments without
changing policy means:

```bash
uv run scripts/reset_policy_std.py source.pt destination.pt --std 0.3
```

Do not introduce action-rate or impact taxes before entry discovery. If a
curriculum boundary causes a metric step-down, extend that stage rather than
hardening earlier.

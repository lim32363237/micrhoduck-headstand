# Stand-to-headstand experiment, 2026-12-17

The original standing policy can reach exclusive shell contact while rolling sideways. In the sensor-refreshed dataset 976 of 1,023 first-support states had an absolute lateral-axis vertical component above 0.5, as did 83 of the 84 first-stage recovery candidates. The integrated maximum progress metric cannot certify the current posture. In 251 complete yaw-zero windows the median nominal COM was 81 mm behind the mean head contact point at first exclusive support. The median lateral COM velocity was −0.29 m/s. These estimates reconstruct the geometry and inertia on the nominal model. Warp supplied the sensor readings.

Recovery model 249 scored 0/256 for each of 25% and 100% speed on the same restricted first-stage distribution, versus 247/256 from target resets. The latter speed comparison uses the same row filters. A separate check after 800 ms of expert balance gave 128/128 and 126/128 two-second holds after −8 and +8 rad/s root pitch perturbations. This changes root velocity alone and retains the previous observation for one control step.

## Controller search

The initial search tested 720, 820, 920 and 980 ms from standing plus 0, 40 and 100 ms after detected support, with 128 randomized environments per group over four generations. No strict frames. The next search moved intervention to 0–600 ms and symmetrized mixed actions. Six generations found promising alignment. Local resampling and refinement yielded a repeatable entry. These searches vary initial conditions and timing together and cannot establish physical impossibility. Warp reported EPA horizon warnings during some searches.

For the fixed candidate, run the entry actor for five steps. For four consecutive eight-step blocks, interpolate clipped entry and converted expert targets by the last scalar of each block (clamped to [0,1]), add the first 14 residuals, average with the bilateral mirror and clip. At 740 ms, return to the entry actor or continue with the converted expert. Expert previous commands use the inverse action mapping. No policy weights were trained here.

## Independent validation

Each cell counts continuous strict holds of at least 100 steps within 180 steps from randomized standing including random yaw. Each arm had 512 trials per seed. Arms use different environment slots, so comparisons are unpaired. Group IDs match success.npz.

| Group | Control | 314 | 2026 |
|---|---|---:|---:|
| 0 | Symmetric blend then expert | 53 | 58 |
| 1 | Without symmetry then expert | 1 | 3 |
| 2 | Symmetric blend then entry | 81 | 70 |
| 3 | Entry alone | 0 | 0 |
| 4 | Without residual then expert | 0 | 0 |
| 5 | Without blend then expert | 0 | 0 |
| 6 | Without symmetry then entry | 2 | 5 |

Group 2 still uses both actors during the blend. 148/151 successes kept the lateral axis within 30° of horizontal throughout. Sampled peak head force reached 40.6 N in this group. Check contact impulses at physics frequency before any hardware work. Nominal geometry searches under symmetric joint constraints left about 38 mm between COM projection and head support at simultaneous feet and head contact. This finite search does not rule out a slower path.

## Reproduce from the project root

Use separate output folders to preserve local runs. The two checkpoints and generated logs are local artifacts. The fixed parameter JSON is sufficient to repeat validation with the two checkpoints.

```bash
entry=logs/rsl_rl/microduck_stand_to_headstand/2026-12-15_21-07-04_sth_quality_frontier_trial/model_1800.pt
expert=logs/rsl_rl/microduck_headstand/2026-12-15_13-06-39_headstand_hold/model_1499.pt
for seed in 314 2026; do
  uv run --no-sync scripts/search_headstand.py "$entry" "$expert" --early --validate docs/headstand_entry_blocks.json --population 512 --seed "$seed" --out "logs/check-$seed"
done
uv run --no-sync scripts/search_headstand.py "$entry" "$expert" --out logs/check-late
uv run --no-sync scripts/search_headstand.py "$entry" "$expert" --early --generations 6 --out logs/check-early
uv run --no-sync scripts/search_headstand.py "$entry" "$expert" --early --refine logs/check-early --seed 123 --generations 5 --out logs/check-refine
MUJOCO_GL=egl uv run --no-sync scripts/analyze_headstand.py logs/check-late --video
uv run --no-sync scripts/check_headstand_transfer.py logs/check-late
```

The success archives contain pre-action actor_obs and post-action frames and history, indexed by step and successful episode. Frame columns are qpos 0–20, qvel 21–40, clipped action 41–54, actuator force 55–68, foot forces 69–74, shell force 75–77, exclusive support, inversion, alignment, speed and strict mask. The archives are demonstrations, not drop-in reset datasets. Keep validation seeds separate from future training data. Collect new demonstrations for a single 61D actor and test from standing on unseen seeds before considering a long PPO run.

## Demonstrations

Seed 8675 with 1024 trials per arm yielded 178 group 2 demonstrations. All 178 passed the lateral-axis and nominal non-foot/non-shell floor contact screen at 50 Hz, as did 148/151 group 2 validation successes. The screen verifies previous actions against the next observation and checks the last delay-buffer entry against the applied command. It cannot exclude impacts between sampled frames.

```bash
uv run --no-sync scripts/search_headstand.py "$entry" "$expert" --early --validate docs/headstand_entry_blocks.json --population 1024 --seed 8675 --out logs/check-demos
uv run --no-sync scripts/filter_headstand_demos.py logs/check-demos
```

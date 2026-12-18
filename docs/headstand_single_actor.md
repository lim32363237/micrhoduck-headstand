# Standalone headstand actor experiment

## Protocol

Start from the 178 screened seed-8675 demonstrations described in [the entry search](headstand_entry_experiment.md). Actor input is the existing 61D observation, including the previous clipped HOME-relative action. Labels are the 14 commands actually applied by the successful controller. No phase, clock, expert, smoothing or extra observations are used at inference. All results are simulated with BAM, randomized yaw, standing pose noise and the transition task's domain randomization.

Split whole trajectories into 143 train and 35 held out. Allocate half the training batch to the first 55 steps and draw the other half over the full episode. Compare fresh MLP weights and normalization to the quality-frontier model 1800 weights and frozen normalization, with and without normalized input noise. Train each variant in the default order to reproduce the RNG stream.

## Screening

Seed 735, 256 independent environments per candidate, 180 steps. Each cell counts trials with at least 100 consecutive strict frames. Strict means only the loaded head shell supports the robot, trunk and head axes are within 35 and 30 degrees of inverted respectively, and root angular speed is at most 0.8 rad/s.

| Initialization | 500 updates | 2,000 | 5,000 |
|---|---:|---:|---:|
| Fresh | 11 | 27 | 35 |
| Entry | 37 | 51 | 39 |
| Fresh with noise | 1 | 47 | 45 |
| Entry with noise | 35 | 39 | 35 |

The selected entry-initialized actor at 2,000 updates scored 114/512 on seed 1907. A standing-only PPO trial used a fresh critic and optimizer, fixed actor normalization, initial std 0.035, fixed learning rate 1e-5, no entropy bonus and the existing strict hold frontier and self-collision terms. After the 64 × 5 smoke test, a 2,048-environment trial scored 96, 62, 46 and 35 out of 512 at iterations 25, 50, 75 and 100 respectively. No PPO checkpoint was promoted. The entry action RMS shift relative to the cloned actor on demonstration frames 0–36 reached 0.0266 by iteration 100. This association does not establish why performance declined.

A separate cross-entropy search adjusts a constant, mirror-symmetric offset to the cloned actor's final linear bias. Candidates see 32 randomized task command trials and 32 with all 13 command inputs zeroed. Score is a two-second success indicator plus a capped 0.25 bonus for hold length, both zeroed if the lateral axis ever exceeds 30° from horizontal. Save the elite mean in the network itself. Evaluate the saved actors independently because the best of 64 noisy sample estimates is optimistic.

## Local reproduction

Use fresh output directories for new trials. Keep the same checkpoint and demonstration paths or substitute equivalent local copies.

```bash
entry=logs/rsl_rl/microduck_stand_to_headstand/2026-12-15_21-07-04_sth_quality_frontier_trial/model_1800.pt
uv run --no-sync scripts/clone_headstand.py "$entry"
uv run --no-sync scripts/benchmark_headstand.py logs/clone/{scratch,warm,scratch_noise,warm_noise}_{500,2000,5000}.pt
bc=logs/clone/warm_2000.pt
MICRODUCK_WARM_START=1 uv run --no-sync scripts/finetune_headstand.py "$bc" logs/clone/smoke
MICRODUCK_WARM_START=1 uv run --no-sync scripts/finetune_headstand.py "$bc" logs/clone/trial --iterations 101 --num-envs 2048
uv run --no-sync scripts/benchmark_headstand.py "$bc" logs/clone/trial/model_{25,50,75,100}.pt --seed 1907 --num-envs 512
uv run --no-sync scripts/optimize_headstand_bias.py "$bc" logs/clone/bias
uv run --no-sync scripts/benchmark_headstand.py "$bc" logs/clone/bias/model_{0..7}.pt --seed 890 --num-envs 512 --zero-commands
```

## Refinement and independent checks

On seed 890 the original clone held for at least two seconds in 100/512 trials. The last first-round bias model (v1) held in 217/512, with 215 also meeting the lateral limit. On separate seed 5038 it held in 195/512, with 193 also meeting the lateral limit. All 193 passed a nominal geometry check over the full 180 frames. For bias search round two (v2) the source was v1, so the stored bias delta is relative to v1.

```bash
v1=logs/clone/bias/model_7.pt
uv run --no-sync scripts/optimize_headstand_bias.py "$v1" logs/clone/round2 --seed 4831
v2=logs/clone/round2/model_7.pt
uv run --no-sync scripts/benchmark_headstand.py "$bc" "$v1" logs/clone/round2/model_{3,7}.pt --seed 9381 --num-envs 1024 --steps 300 --zero-commands
uv run --no-sync scripts/benchmark_headstand.py "$v2" --seed 4189 --num-envs 1024 --zero-commands --out logs/clone/final
MUJOCO_GL=egl uv run --no-sync scripts/compare_headstand.py logs/clone/final
uv run --no-sync scripts/export.py Mjlab-StandToHeadstand-Flat-MicroDuck --checkpoint-file "$v2" --onnx-file logs/clone/entry_v2.onnx --num-envs 1
```

The actor uses HOME + clip(output, −1, 1) at 50 Hz. The command override writes exact zeros to all 13 command slots only during benchmark evaluation. Bias search uses a mix of zero and task commands. Reported forces are norms of the shell sensor sampled once per control frame. Shorter impact peaks can be missed. The video samples the median peak force episode from each outcome, with the strict gate and load read directly from the recorded rollout. No hardware validation has been performed.

### Held-out results

In 6 s on seed 9381 the clone, v1, round-two generation 3 and v2 scored 226, 399, 507 and 518 two-second holds respectively in 1,024 randomized trials each. With the 30° lateral limit and a continuous hold for the last two seconds the counts were 216, 387, 493 and 503.

In 3.6 s on seed 4189, v2 reached both attitude thresholds during exclusive support 764/1024 times, reached strict at least once 716 times, held 0.5 s 583 times and held 2 s 512 times. Of these 512, 509 passed the lateral screen and a nominal MuJoCo contact audit of every 20 ms frame for other non-foot collision geometries. 502 stayed strict throughout the final two seconds and met the lateral limit. The screened successes by BAM lag were 129/261, 121/242, 122/247 and 137/274 for 15 through 30 ms. Their median sampled peak shell force was 17.74 N and the highest was 38.02 N. Across all 1024 trials the highest sampled value was 43.3 N.

The v2 comparison video shows environments 302 and 147 with strict holds of 2.62 s and 1.58 s. The latter reaches balance then tips over. ONNX Runtime and the normalized PyTorch network agreed within 1.1e-6 on 180 observations with zeroed commands. This is a numerical comparison only, not a hardware or runtime rollout.

### Failure timing and third search

The seed 4189 v2 traces contain 260 trials that never met both orientation thresholds during exclusive support, 48 that met the orientation thresholds without reaching the strict speed gate on the same frame, 133 with a strict hold below 0.5 s and 71 with a strict hold from 0.5 s to under 2 s. The remaining 512 held for at least 2 s. At first exclusive support, median head alignment was 0.412 in the never-aligned group and 0.593 in the successful group. These are rollout associations.

```bash
uv run --no-sync scripts/summarize_headstand_failures.py logs/clone/final/run0.npz
uv run --no-sync scripts/optimize_headstand_bias.py "$v2" logs/clone/round3 --seed 6021
uv run --no-sync scripts/benchmark_headstand.py "$v2" logs/clone/round3/model_{3,7}.pt --seed 7739 --num-envs 1024 --steps 300 --zero-commands
```

On seed 7739, v2, round-three generation 3, and generation 7 passed 524, 550, and 536 of 1,024 trials, respectively. The pass criterion was a continuous strict hold for the final two seconds and a lateral axis within 30° of horizontal throughout the six-second trial. On confirmation seed 2157, generation 3 passed 1,133/2,048 versus 1,023/2,048 for v2. The candidates ran in separate randomized slots. Geometry alignment rose from 1,520 to 1,745 of 2,048 and peak sampled shell force across all trials was 43.8 N versus 43.9 N for v2. Some rollouts emitted an EPA horizon warning. The force measurements are control-frame samples.

```bash
v3=logs/clone/round3/model_3.pt
uv run --no-sync scripts/benchmark_headstand.py "$v2" "$v3" --seed 2157 --num-envs 2048 --steps 300 --zero-commands
uv run --no-sync scripts/export.py Mjlab-StandToHeadstand-Flat-MicroDuck --checkpoint-file "$v3" --onnx-file logs/clone/entry_v3.onnx --num-envs 1
```

### Fourth search with symmetric gains

For each output channel, fold the positive gain into its final weight row and apply the same gain to its bias before adding the offset. Paired joints share a gain while the offsets follow the signed mirror table. This preserves the original action clipping order. Seed 9462 produced 600, 635 and 641 passes out of 1,024 per model for v3, generation 3 and generation 7. Select generation 7 for confirmation.

```bash
v3=logs/clone/round3/model_3.pt
v4=logs/clone/round4/model_7.pt
uv run --no-sync scripts/optimize_headstand_bias.py "$v3" logs/clone/round4 --seed 7601 --gains
uv run --no-sync scripts/benchmark_headstand.py "$v3" logs/clone/round4/model_{3,7}.pt --seed 9462 --num-envs 1024 --steps 300 --zero-commands
uv run --no-sync scripts/benchmark_headstand.py "$v3" "$v4" --seed 13772 --num-envs 2048 --steps 300 --zero-commands
uv run --no-sync scripts/export.py Mjlab-StandToHeadstand-Flat-MicroDuck --checkpoint-file "$v4" --onnx-file logs/clone/entry_v4.onnx --num-envs 1
```

Confirmation on seed 13772 gave 1,112/2,048 passes for v3 and 1,295/2,048 for v4. Both started from standing with zero actor command slots. The criterion requires a lateral-axis excursion within 30 degrees throughout and continuous strict balance for the last two seconds of six. Peak control-frame shell force across trials was 43.6 N for v3 and 44.8 N for v4.

### Fifth search with shell load scoring

Start from v4 and sample 96 trials per candidate, half with exact zero commands. Subtract 0.01 per newton of mean peak shell load across the nine highest-load trials. This is a search tradeoff chosen for the experiment. Peak forces are sampled at 50 Hz. The evaluation reports the 90th percentile, mean of the largest floor(N/10) peaks and maximum across all starts.

```bash
v4=logs/clone/round4/model_7.pt
uv run --no-sync scripts/optimize_headstand_bias.py "$v4" logs/clone/round5 --seed 18832 --gains --peak-weight 0.01 --repeats 96
uv run --no-sync scripts/benchmark_headstand.py "$v4" logs/clone/round5/model_{3,7}.pt --seed 5261 --num-envs 1024 --steps 300 --zero-commands
```

Seed 5261 produced 643 passes for v4 and 706 each for generations 3 and 7. Generation 7 had a slightly lower upper-tail mean (35.45 versus 35.55 N). On confirmation seed 62173 with 2,048 starts per model and the same 6 s zero-command protocol, v4 passed 1,309 and v5 passed 1,390. Mean peak in the top decile was 35.2 and 35.3 N respectively. Warp emitted an EPA horizon warning during confirmation. ONNX versus PyTorch maximum absolute error was 1.26e-6 or less on 180 zero-command frames.

```bash
v5=logs/clone/round5/model_7.pt
uv run --no-sync scripts/benchmark_headstand.py "$v4" "$v5" --seed 62173 --num-envs 2048 --steps 300 --zero-commands
uv run --no-sync scripts/export.py Mjlab-StandToHeadstand-Flat-MicroDuck --checkpoint-file "$v5" --onnx-file logs/clone/entry_v5.onnx --num-envs 1
```

### Lateral response experiment, 2026-12-18

On seed 4212, 893 of 1,024 v5 rollouts entered strict balance. For the 151 that subsequently failed to hold for two seconds, median absolute lateral-axis vertical component rose from 0.118 at first strict entry to 0.184 after 300 ms. For the 742 that held for two seconds it rose from 0.041 to 0.057. These 3.6 s diagnostic rollouts motivated a sensitivity test.

Let M mirror a raw action using the signed servo permutation. Split the action into symmetric (a + Ma)/2 and antisymmetric (a − Ma)/2 components. Scale the latter before clipping. On seed 26912 with 512 six-second trials per arm, scales 0, 0.25, 0.5, 0.75, 0.9, 1 and 1.1 passed 232, 75, 96, 281, 343, 367 and 311 times. A shared scale of 0.75 increased alignment from 459 to 473 but lost 86 complete holds. The follow-up searches scales independently by joint, tied across matching legs, within 0.85–1.15. It applies the same linear map to the final weight rows and biases.

```bash
v5=logs/clone/round5/model_7.pt
uv run --no-sync scripts/headstand_symmetry_sweep.py "$v5" logs/clone/sym6 0 .25 .5 .75 .9 1.1
uv run --no-sync scripts/benchmark_headstand.py "$v5" logs/clone/sym6/*.pt --seed 26912 --num-envs 512 --steps 300 --zero-commands
uv run --no-sync scripts/optimize_headstand_bias.py "$v5" logs/clone/round6 --lateral --seed 50267 --peak-weight 0.01
uv run --no-sync scripts/benchmark_headstand.py "$v5" logs/clone/round6/model_{3,7}.pt --seed 31978 --num-envs 1024 --steps 300 --zero-commands
```

Seed 31978 yielded 700/1024 complete passes for v5 and 705 and 720 for lateral generations 3 and 7. A control search started from the same v5 weights with the same budget and changed symmetric output gains and offsets. On seed 85372, v5, lateral generation 7 and gain generation 7 scored 1416, 1453 and 1455 passes out of 2048 respectively. Seed 90731 confirmed the gain candidate at 1495 versus 1405 for v5. Applying the gain candidate's gain and offset after the lateral candidate on that seed scored 1474. Retain gain generation 7 as v6. The lateral search emitted an EPA horizon warning.

```bash
v6=logs/clone/gain6/model_7.pt
uv run --no-sync scripts/optimize_headstand_bias.py "$v5" logs/clone/gain6 --gains --seed 50267 --peak-weight 0.01
uv run --no-sync scripts/benchmark_headstand.py "$v5" logs/clone/round6/model_7.pt "$v6" --seed 85372 --num-envs 2048 --steps 300 --zero-commands
uv run --no-sync scripts/export.py Mjlab-StandToHeadstand-Flat-MicroDuck --checkpoint-file "$v6" --onnx-file logs/clone/entry_v6.onnx --num-envs 1
```

### Inversion-dependent lateral correction

A ridge readout from the last hidden layer estimates projected gravity y times positive projected gravity z, using the original screened demonstrations. The target is near zero while upright. The readout is approximate and can affect entry. It had RMSE 0.00551 on the separate confirm demonstration archive (target RMS 0.0979). Search a signed vector of corrections with odd bilateral parity, then add its outer product with the readout to the final affine layer. Both branches start from v6. Discard the initial tilt7 run because enumerating unique child modules omitted shared ELUs. The corrected implementation checks the unmodified network output before applying any correction.

```bash
v6=logs/clone/gain6/model_7.pt
uv run --no-sync scripts/optimize_headstand_bias.py "$v6" logs/clone/gain7 --gains --seed 8806 --peak-weight 0.01
uv run --no-sync scripts/optimize_headstand_bias.py "$v6" logs/clone/tilt7_fixed --tilt logs/diagnosis/demos/screened.npz --seed 8806 --peak-weight 0.01
uv run --no-sync scripts/benchmark_headstand.py "$v6" logs/clone/gain7/model_7.pt logs/clone/tilt7_fixed/model_7.pt --seed 23082 --num-envs 1536 --steps 300 --zero-commands
```

Seed 23082 yielded 1108, 1135 and 1178 passes out of 1536 for v6, gain-only and tilt-only. On seed 81731 v6, tilt-only and the composition passed 1451, 1531 and 1598 of 2048 trials. The composition applies the gain search's affine transform to the tilt actor before clipping. To reproduce the local candidate using the two runs above, execute from the project root.

```python
import torch

def read_actor(run):
    return torch.load(f"logs/clone/{run}/model_7.pt", weights_only=False, map_location="cpu")

state = read_actor("tilt7_fixed")
actor = state["actor_state_dict"]
post = read_actor("gain7")["infos"]["bias_search"]
gain = torch.tensor(post["gain"])
actor["mlp.6.weight"] *= gain[:, None]
actor["mlp.6.bias"] = gain * actor["mlp.6.bias"] + torch.tensor(post["delta"])
state["infos"]["post_gain"] = post
torch.save(state, "logs/clone/combined7.pt")
```

```bash
v7=logs/clone/combined7.pt
uv run --no-sync scripts/benchmark_headstand.py "$v6" "$v7" --seed 46289 --num-envs 2048 --steps 300 --zero-commands
uv run --no-sync scripts/export.py Mjlab-StandToHeadstand-Flat-MicroDuck --checkpoint-file "$v7" --onnx-file logs/clone/entry_v7.onnx --num-envs 1
```

### Two-axis feedback experiment

Start both searches from v7. The roll branch fits another lateral correction. The pitch branch fits the product of positive projected gravity z and projected gravity x minus the median x over the final second of the screened demonstrations (0.41125). The pitch correction has even mirror parity. Its held-out readout RMSE was 0.0121 against target RMS 0.0526. For the combined candidate, use the v7 network and add the two independently fitted last-layer changes. Each final affine tensor is roll + (pitch − v7).

```bash
v7=logs/clone/combined7.pt
demo=logs/diagnosis/demos/screened.npz
uv run --no-sync scripts/optimize_headstand_bias.py "$v7" logs/clone/tilt8 --tilt "$demo" --seed 78312 --peak-weight 0.01
uv run --no-sync scripts/optimize_headstand_bias.py "$v7" logs/clone/pitch8 --tilt "$demo" --axis pitch --seed 78312 --peak-weight 0.01
```

Seed 78641 yielded 807, 838, 803 and 834 passes per 1,024 trials for v7, roll, pitch and combined respectively. The pitch search emitted an EPA horizon warning. Select roll alone as v8. On independent seed 96731 v7 passed 2441/3072 and v8 passed 2547/3072. Peak sampled shell force was 42.1 and 42.3 N respectively. The exported v8 model matched PyTorch within 1.55e-6 across 180 zero-command observations.

```bash
v8=logs/clone/tilt8/model_7.pt
uv run --no-sync scripts/benchmark_headstand.py "$v7" "$v8" --seed 96731 --num-envs 3072 --steps 300 --zero-commands
uv run --no-sync scripts/export.py Mjlab-StandToHeadstand-Flat-MicroDuck --checkpoint-file "$v8" --onnx-file logs/clone/entry_v8.onnx --num-envs 1
```

### Roll-rate feedback experiment

On seed 7213 v8 passed 833/1024 six-second trials. Of the remaining trials 65 never entered strict balance and 126 entered it but failed final acceptance. In the latter group, median absolute vertical velocity of the lateral unit axis 300 ms after first strict entry was 0.497 per second versus 0.116 in passes. Passes by recorded BAM lag were 188/242, 203/243, 214/264 and 228/275 for 15–30 ms. This sample shows no monotonic decline with increasing lag.

The new readout target is 0.08 × (gz × wx − gx × wz) × clamp(gz, 0, 1), using projected gravity and body gyro in actor observation coordinates. The 80 ms factor scales the instantaneous rate to four control intervals. The readout is approximate, with held-out demonstration RMSE 0.0034 and target RMS 0.0084. Its output correction has odd mirror parity. The control search optimizes symmetric gains and offsets. Both start from v8.

```bash
v8=logs/clone/tilt8/model_7.pt
uv run --no-sync scripts/optimize_headstand_bias.py "$v8" logs/clone/gain9 --gains --seed 39016 --peak-weight 0.01
uv run --no-sync scripts/optimize_headstand_bias.py "$v8" logs/clone/rate9 --tilt logs/diagnosis/demos/screened.npz --axis roll_rate --seed 39016 --peak-weight 0.01
```

Apply the gains after the rate correction for a third candidate.

```python
import torch

def load_run(name):
    return torch.load(f"logs/clone/{name}/model_7.pt", map_location="cpu", weights_only=False)

state = load_run("rate9")
post = load_run("gain9")["infos"]["bias_search"]
actor = state["actor_state_dict"]
gain = torch.tensor(post["gain"])
actor["mlp.6.weight"] *= gain[:, None]
actor["mlp.6.bias"] = gain * actor["mlp.6.bias"] + torch.tensor(post["delta"])
state["infos"]["post_gain"] = post
torch.save(state, "logs/clone/combined9.pt")
```

On seed 86157 the v8, gain-only, rate-only and combined candidates passed 1236, 1249, 1246 and 1273 of 1536 trials respectively. The apparent combined advantage did not reproduce on seed 91257. V8 passed 3369/4096 and combined passed 3358/4096. Mean upper-decile peak load was 34.04 versus 34.13 N. The experimental entry_v9.onnx matched the combined checkpoint within 1.39e-6 over 180 frames. Keep v8 ahead of this candidate.

```bash
uv run --no-sync scripts/benchmark_headstand.py "$v8" logs/clone/{gain9,rate9}/model_7.pt logs/clone/combined9.pt --seed 86157 --num-envs 1536 --steps 300 --zero-commands
uv run --no-sync scripts/benchmark_headstand.py "$v8" logs/clone/combined9.pt --seed 91257 --num-envs 4096 --steps 300 --zero-commands
uv run --no-sync scripts/optimize_headstand_bias.py "$v8" logs/clone/roll9 --tilt logs/diagnosis/demos/screened.npz --zero-commands --seed 34239 --peak-weight 0.01
uv run --no-sync scripts/benchmark_headstand.py "$v8" logs/clone/roll9/model_7.pt --seed 78420 --num-envs 3072 --steps 300 --zero-commands
```

On seed 78420, the all-idle lateral-angle search passed 2540/3072 versus 2553/3072 for v8. Upper-decile means were 34.09 and 33.84 N respectively. Neither follow-up demonstrated a reproducible gain.

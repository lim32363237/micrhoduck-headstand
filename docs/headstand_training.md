# Microduck 倒立训练

`Mjlab-Headstand-Flat-MicroDuck` 是平地倒立保持任务。机器人在接近倒立的姿态复位，策略学习只用头顶承重、双脚离地并维持倒置。正常站立进入倒立由独立的实验任务 `Mjlab-StandToHeadstand-Flat-MicroDuck` 训练；其当前状态和验收标准见 [stand_to_headstand_training.md](stand_to_headstand_training.md)。

## 服务器配置

建议用 Linux x86-64，单张 RTX 4090（24 GB 显存），8 vCPU、32 GB 内存、至少 50 GB 可用 SSD 空间。Ubuntu 22.04 或 24.04 均可作为部署起点。先用 2048 个环境试训，有显存和吞吐余量再试 4096。16 GB 显存机器可从 512–1024 个环境起测。环境数和显存是试跑建议，实际以服务器测量为准。 [NVIDIA RTX 4090 规格](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/)

准备 `uv`、Python 3.12、NVIDIA 驱动，以及访问 PyPI 和 GitHub 的网络。项目通过锁文件安装 PyTorch 2.9.1、mjlab 1.3.0、Warp 1.12.0 和 BAM。Linux x86-64 的锁文件选用 CUDA 12.8 运行库，可选 NVIDIA R570 或更新的兼容驱动。启动脚本会分别检查 PyTorch 和 Warp 的 CUDA 可用性。Apple Silicon Mac 可用于编辑和 CPU 仿真评估。 [mjlab 训练平台要求](https://github.com/mujocolab/mjlab#getting-started) [NVIDIA CUDA 12.8 版本说明](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)

## 解包与训练

在服务器解包并进入 `microduck-headstand` 目录。先确认 `nvidia-smi` 能看到显卡，再运行以下任一命令。

```bash
# 仅安装锁定依赖、检查 CUDA、跑 64 个环境 × 5 次迭代
bash scripts/train_headstand.sh smoke

# 冒烟测试通过后启动 2048 个环境 × 1500 次迭代
bash scripts/train_headstand.sh train 2048 1500
```

两种模式都会先跑 8 个 BAM 环境的三秒零动作基线，记录平均最长保持时间。然后校验冒烟测试生成的 checkpoint，并用 ONNX Runtime 检查导出模型的 61 维输入、14 维输出和推理数值。`train` 模式在本次冒烟测试和导出检查通过后启动一轮新的训练。训练日志、TensorBoard 事件和权重保存在 `logs/rsl_rl/microduck_headstand/`。

如需比较初始姿态，在依赖安装后运行以下命令。`roulade` 是来自官方翻滚任务的对照，`headstand` 是倒立候选。姿态脚本使用 CPU MuJoCo 中的 XML 位置执行器，训练场景使用 BAM。训练中的保持时间可看 `Episode_Metrics/headstand_longest_hold_s`，这是每回合最长的连续有效保持秒数，满分约三秒。

```bash
uv run --no-sync python scripts/probe_headstand.py --pose roulade --trials 3
uv run --no-sync python scripts/probe_headstand.py --pose headstand --trials 10
```

成功回合也可用本地 checkpoint 重放。远程机通过浏览器访问 Viser 时可按服务器权限使用 SSH 端口转发。

```bash
uv run --no-sync play Mjlab-Headstand-Flat-MicroDuck \
  --checkpoint-file logs/rsl_rl/microduck_headstand/RUN_DIR/model_STEP.pt \
  --num-envs 1 --viewer viser
```

运行前将 `RUN_DIR` 和 `STEP` 替换为实际文件名。恢复同次训练可使用项目原生 `train` 命令的 `--agent.resume True`、`--agent.load-run` 和 `--agent.load-checkpoint`，并填入原运行的环境数。导出的 ONNX 包含网络和观测归一化，回放使用上述任务的动作映射。

## 源码阅读顺序

1. [翻滚配置](../src/mjlab_microduck/tasks/microduck_roulade_env_cfg.py) 提供平地训练、接触模型、BAM 和与行走一致的 61 维演员观测。
2. [倒立配置](../src/mjlab_microduck/tasks/microduck_headstand_env_cfg.py) 分别配置头顶与其他部位的触地传感器，并显式保留这些重命名后的碰撞体；头顶支撑使用有摩擦的三维接触。任务换成倒立复位和保持奖励，第一阶段的关节目标为 `倒立参考角 + 0.4 × 策略动作`。用本任务的 `play` 保持这一动作映射。
3. [复位、奖励与指标](../src/mjlab_microduck/tasks/mdp.py) 从 `reset_headstand_state`、`headstand_hold_reward`、`HeadstandLongestHold` 读起。奖励以头顶承重且无其他触地为前提，再按躯干倒置程度、头顶朝向和角速度打分。
4. [倒立姿态参数](../src/mjlab_microduck/robot/headstand_pose.py) 由仿真脚本和训练共同读取。`HEADSTAND_SPAWN_Z` 来自最终启用碰撞网格的实测落地高度；训练启动脚本还要求 BAM 零动作基线至少短暂通过严格倒立门控。远程首跑若快速翻倒，先检查该姿态在两种执行器下的最长保持和触地点。

本包基于官方代码提交 `b02fdea4`，附带依赖锁和模型资产。GPU 冒烟测试由服务器执行，训练收敛需要看实际回放和指标。

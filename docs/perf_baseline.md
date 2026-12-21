# 性能基线（Performance Baseline）

> 首次基线在 M1 阶段记录；后续里程碑对比使用同一脚本 `experiments/e3_perf.py`。

## 基线（2026-12-20，FakeEngine 与真实 BlueSky）

| 引擎 | N | env steps/s | sim steps/s | step 延迟 p50 (ms) | step 延迟 p95 (ms) |
| --- | --- | --- | --- | --- | --- |
| bluesky | 1 | 3.49 | 174.5 | 291.0 | 348.9 |
| bluesky | 5 | 3.10 | 154.9 | 313.8 | 387.0 |
| bluesky | 10 | 3.01 | 150.5 | 329.6 | 380.8 |
| bluesky | 20 | 2.94 | 147.2 | 334.1 | 425.8 |
| bluesky | 50 | 2.93 | 146.4 | 351.7 | 380.2 |
| bluesky | 100 | 3.10 | 154.9 | 323.0 | 386.7 |

配置：Dense 场景，`dt_sim=0.1 s`，`decision_interval=5 s`，每 env step 50 个子步，RandomPolicy，15 个 env step。

说明：

- 延迟主要来自 BlueSky 内部子步推进；平台侧（观测/奖励/终止/记录关闭）随 N 增长平缓。
- 若需更高吞吐，可减小 `decision_interval / dt_sim` 比值或使用多进程并行（每进程一个引擎实例）。
- 复测命令：`uv run python experiments/e3_perf.py --engine bluesky --steps 15 --n-list 1,5,10,20,50`

## 训练更新耗时（train-002，2026-12-21）

目的：量化 PPO 更新（`update`）相对采样（`collect`）的耗时占比，判断 GPU 是否有收益。

本机环境：18 逻辑 CPU，torch 2.16.0+cpu，CUDA 不可用（无 GPU）；FakeEngine，crossing 4 架，`hidden=[64,64]`、`epochs=10`、`minibatch_size=64`、`lr=2e-3`、`reward_scale=0.02`，rollout 1024 步，3 次重复。

| 阶段 | 设备 | 耗时 |
| --- | --- | --- |
| collect 1024 步（FakeEngine） | CPU | 3.88 s |
| update（1024 步缓冲 × 10 epochs） | CPU | 2.17 / 2.44 / 2.29 s（最小 2.17 s） |
| evaluate 5 个评估种子 | CPU | 5.02 s |

结论与限制：

- 正式实验用真实 BlueSky 引擎，采样约 3 env steps/s，1024 步 rollout 约 340 s；CPU 上 update 约 2.2 s，占比 < 1%。因此把 PPO 更新放到 GPU 预计对总墙钟几乎无影响（网络为 `[64,64]` MLP）。
- 本机无 CUDA 设备，`--device cuda` 分支（含不可用时的报错）已实现并测试；GPU 实测需在带 CUDA 的机器上执行并回填本表。
- 复测命令：`uv run python scripts/bench_update.py --devices cpu,cuda --out results/update_bench.json`

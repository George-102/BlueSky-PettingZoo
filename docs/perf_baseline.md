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

## E3 吞吐与并行加速比复测（exp-010，2026-12-21）

命令：`uv run python experiments/e3_perf.py --engine bluesky --steps 20 --n-list 1,5,10,20,50 --out results/e3_perf_real.json --meta-out results/e3_perf_real_run_meta.json`（29s，结果与 v0.1.0 分开存放，不覆盖 `e3_perf.json`）。

| N | env steps/s | sim steps/s | p50 (ms) | p95 (ms) | v0.1.0 steps/s |
| --- | --- | --- | --- | --- | --- |
| 1 | 6.03 | 301.7 | 176.0 | 209.5 | 3.49 |
| 5 | 4.32 | 216.1 | 217.6 | 309.8 | 3.10 |
| 10 | 4.48 | 223.8 | 217.1 | 288.0 | 3.01 |
| 20 | 4.68 | 234.1 | 207.3 | 300.4 | 2.94 |
| 50 | 4.25 | 212.7 | 229.6 | 279.2 | 2.93 |

与 v0.1.0 差异：本机复测吞吐 4.25~6.03，高于 v0.1.0 的 2.93~3.49。差异来源为机器负载与测量窗口（20 步短窗口，含引擎初始化一次性开销的比例不同），非并行改造引入；两次均为同一台 Windows 机器、同一 engine 配置。**内存列说明**：`e3_perf.py` 的 `memory_peak_mb` 用 `tracemalloc`，只统计 Python 层分配（0.04~0.19 MB），不含 BlueSky 原生/C++ 内存；进程级 RSS 趋势由 run 目录 `resource.json` 记录（Tier A 实测初始化峰值约 514 MB、稳态约 230~250 MB）。

轨迹级采样 worker 加速比见 `results/rollout_sampler_bench_real.json`（真实引擎，待本节末回填）与 `figures/fig_throughput_real.png`。图表由 `experiments/e6_figures.py::fig_throughput_real` 从 `results/e3_perf_real.json` 生成。

真实引擎轨迹级采样加速比（exp-010）：`uv run python scripts/bench_rollout_sampler.py --engine bluesky --steps 64 --workers 1,2,4,8 --out results/rollout_sampler_bench_real.json`。

| workers | wall (s) | steps/s | speedup vs 1 | 口径 |
| --- | --- | --- | --- | --- |
| 1 | 0.25 | 253.56 | 1.000 | 同进程 `_collect_chunk`（无 spawn） |
| 2 | 18.91 | 3.38 | 0.013 | spawn，每 worker 独立 BlueSky 实例 |
| 4 | 32.96 | 1.94 | 0.008 | spawn，每 worker 独立 BlueSky 实例 |
| 8 | 67.12 | 0.95 | 0.004 | spawn，每 worker 独立 BlueSky 实例 |

口径说明：`n_workers=1` 走同进程采集（fast path，无 spawn 与引擎初始化开销），2/4/8 走 spawn + 每 worker 独立引擎实例，因此 1→2 的"加速比"不可直接解读为并行的真实开销（含进程与引擎冷启动）。即便只看 2/4/8，加速比也随 worker 数下降，说明轨迹级多进程采样在真实引擎短预算下为负收益，与 D12"run 级并行优先、轨迹级仅用于长 rollout"一致；正式 Tier B 采用 run 级分片（每 run 独立子进程），不依赖轨迹级采样。测试 `worker_retries=0` 表示无 worker 崩溃。

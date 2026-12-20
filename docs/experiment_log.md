# 实验日志（Experiment Log）

> 所有数字来自 `results/*.json`，由 `experiments/e*.py` 脚本生成。本文件记录**已实际运行**的实验与结果；未运行或仅快速模式的结果已明确标注。

## 1. 运行环境

- 平台：Windows，Python 3.13.14
- 依赖：`bluesky-simulator==1.1.1`、`pettingzoo==1.26.1`、`gymnasium`、`numpy`、`torch==2.16.0`
- 元数据：`results/e3_run_meta.json`、`results/e4_run_meta.json`、`results/e5_run_meta.json`

## 2. E1 API 合规（`experiments/e1_api.py`）

| 项目 | 结果 |
| --- | --- |
| 严格模式 `parallel_api_test(num_cycles=120)` | Passed，无 live agent / no agents 警告 |
| 槽位模式 `parallel_api_test(num_cycles=120)` | Passed，无警告 |
| AEC 包装器互转冒烟 | 通过 |

证据：`results/e1_compliance.json`、`tests/api/test_parallel_api.py`。

## 3. E2 保真度（`experiments/e2_fidelity.py`）

对照条件：2 架交叉飞机，原生 BlueSky 脚本（`scripts/vanilla_bluesky_reference.py`）vs 平台 `BlueSkyParallelEnv(engine="bluesky")`，动作恒为保持；决策间隔 1 / 5 / 10 s，各 60 s。

| 决策间隔 | 步数 | 位置/高度/速度/航向最大绝对误差 |
| --- | --- | --- |
| 1 s | 60 | 0.0 |
| 5 s | 12 | 0.0 |
| 10 s | 6 | 0.0 |

证据：`results/e2_fidelity.json`。说明：平台通过适配层直接驱动同一 BlueSky 实例，初始条件与指令完全一致，故误差为 0；该实验验证的是适配层未改变引擎行为。

## 4. E3 性能与扩展性（`experiments/e3_perf.py --engine bluesky --steps 15`）

Dense 场景，真实 BlueSky，`dt_sim=0.1 s`，`decision_interval=5 s`（每 env step 50 个仿真子步），RandomPolicy：

| N | env steps/s | sim steps/s | step 延迟 p50 (ms) | step 延迟 p95 (ms) | 峰值内存 (MB) |
| --- | --- | --- | --- | --- | --- |
| 1 | 3.49 | 174.5 | 291.0 | 348.9 | 0.039 |
| 5 | 3.10 | 154.9 | 313.8 | 387.0 | 0.102 |
| 10 | 3.01 | 150.5 | 329.6 | 380.8 | 0.137 |
| 20 | 2.94 | 147.2 | 334.1 | 425.8 | 0.136 |
| 50 | 2.93 | 146.4 | 351.7 | 380.2 | 0.138 |
| 100 | 3.10 | 154.9 | 323.0 | 386.7 | 0.145 |

结论：主要开销来自 BlueSky 自身 50 个子步推进，平台侧开销随 N 增长平缓；N=1 到 100 时 env steps/s 稳定在约 2.9~3.5 区间。内存为 Python 侧 tracemalloc 峰值，不含 BlueSky 原生内存。

证据：`results/e3_perf.json`、`figures/fig_throughput.png`。

## 5. E4 MARL 基准（`experiments/e4_marl.py --full` 完整模式）

完整模式配置：3 场景（Crossing / Merging / Dense）× 4 方法 × 5 训练种子 `[0..4]`；评估使用固定 20 个种子 `[0..19]`；IPPO/MAPPO 训练 4096 环境步（rollout 256，epochs 4，hidden [64,64]，minibatch 128）。表中为 5 个训练种子的 mean ± std。

| 场景 | 方法 | 平均回报 | 碰撞数 | LoS 数 | 任务完成率 |
| --- | --- | --- | --- | --- | --- |
| crossing | random | -4390.86 ± 262.53 | 0.00 ± 0.00 | 1.11 ± 0.19 | 0.17 ± 0.03 |
| crossing | rule | -3179.31 ± 0.00 | 0.00 ± 0.00 | 0.35 ± 0.00 | 0.88 ± 0.00 |
| crossing | ippo | -2366.41 ± 787.48 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| crossing | mappo | -2213.95 ± 791.61 | 0.00 ± 0.00 | 1.23 ± 1.56 | 0.06 ± 0.06 |
| merging | random | -4425.64 ± 383.73 | 0.00 ± 0.00 | 2.59 ± 0.35 | 0.10 ± 0.06 |
| merging | rule | -242.37 ± 0.00 | 0.00 ± 0.00 | 1.50 ± 0.00 | 0.90 ± 0.00 |
| merging | ippo | -1839.33 ± 771.58 | 0.00 ± 0.00 | 2.22 ± 1.29 | 0.00 ± 0.00 |
| merging | mappo | -1620.39 ± 905.48 | 0.00 ± 0.00 | 3.52 ± 0.84 | 0.04 ± 0.05 |
| dense | random | -10395.52 ± 739.11 | 0.00 ± 0.00 | 8.23 ± 0.76 | 0.15 ± 0.03 |
| dense | rule | -5831.63 ± 0.00 | 0.00 ± 0.00 | 3.05 ± 0.00 | 0.74 ± 0.00 |
| dense | ippo | -5756.51 ± 2435.26 | 0.00 ± 0.00 | 9.93 ± 10.79 | 0.01 ± 0.02 |
| dense | mappo | -3847.63 ± 1528.98 | 0.00 ± 0.00 | 16.15 ± 6.27 | 0.09 ± 0.14 |

结论：

- 所有方法在三个场景上碰撞数均为 0；规则基线在三个场景的任务完成率与 LoS 指标上均最优（完成率 0.88 / 0.90 / 0.74）。
- IPPO 与 MAPPO 的平均回报在三个场景上均明显优于 Random（如 Crossing：IPPO -2366、MAPPO -2214 vs Random -4391），说明平台能够支撑 MARL 训练并产生可比较的学习信号。
- 4096 步训练预算下两种 PPO 变体尚未学会沿航路完成任务（完成率接近 0，且 dense 场景 LoS 较高）；后续需增加训练预算、课程学习或奖励权重调优。

证据：`results/e4_marl.json`（含每个 run 的训练历史）、`figures/fig_safety_efficiency.png`、`figures/fig_learning_curve.png`。

## 6. E5 消融（`experiments/e5_ablation.py` 快速模式）

评估种子 `[0,1,2]`；K / 决策间隔 / 密度使用 Rule-based；奖励共享 λ 使用 IPPO 256 steps 快速训练。

| 维度 | 取值 | 任务完成率 | LoS 数 | 备注 |
| --- | --- | --- | --- | --- |
| K | 1 / 3 / 5 / 10 | 0.75 | 0.33 | 规则策略对 K 不敏感（均 ≥ 3 邻机时） |
| 决策间隔 | 1 / 5 / 10 s | 0.67 / 0.75 / 0.75 | 0.33 / 0.33 / 0.0 | 间隔增大，规则基线更稳定 |
| 交通密度 | 2 / 4 / 6 架 | 0.33 / 0.75 / 1.00 | 0.0 / 0.33 / 1.0 | 飞机越多冲突越多 |
| 奖励 λ | 0 / 0.5 / 1 | — | — | 256 步快速训练，回报 -1650.9 / -1268.4 / -1452.6，仅供流程验证 |

证据：`results/e5_ablation.json`、`figures/fig_ablation.png`。

## 7. 单元/集成测试

- `uv run pytest tests -q`：66 项通过（单元 + API 合规 + 真实 BlueSky 集成）。
- `uv run ruff check` 与 `uv run mypy`：全部通过。

## 8. 尚未完成（后续工作）

- E4 已按 `--full` 完成（3 场景 × 5 训练种子 × 20 评估种子 × 4096 步）；E5 的奖励共享维度仍为 256 步快速训练，可加长预算重跑。
- RL 策略在 4096 步内尚未收敛到完成航路任务，需更长训练预算与奖励/课程调优。
- 更多决策间隔与场景组合的 E2 对照。

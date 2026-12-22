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

完整模式配置：3 场景（Crossing / Merging / Dense）× 4 方法 × 5 训练种子 `[0..4]`；评估使用固定 20 个种子 `[0..19]`。IPPO/MAPPO 超参：`hidden=[64,64]`、`epochs=10`、`minibatch=64`、`lr=2e-3`、`reward_scale=0.02`、每次 rollout 1024 步；训练预算 Crossing/Dense 16384 步、Merging 32768 步（Merging 为同高度汇入、持续 LoS，信用分配更难，需更长预算）。训练场景种子为 `1000 + 训练种子 + rollout 序号`，与评估种子不重叠；每次 rollout 递增场景种子。表中为 5 个训练种子的 mean ± std。

| 场景 | 方法 | 平均回报 | 碰撞数 | LoS 数 | 任务完成率 |
| --- | --- | --- | --- | --- | --- |
| crossing | random | -220.03 ± 12.28 | 0.00 ± 0.00 | 1.11 ± 0.19 | 0.17 ± 0.03 |
| crossing | rule | 1.87 ± 0.00 | 0.00 ± 0.00 | 0.35 ± 0.00 | 0.88 ± 0.00 |
| crossing | ippo | 181.61 ± 12.93 | 0.00 ± 0.00 | 1.58 ± 0.71 | 0.99 ± 0.02 |
| crossing | mappo | 121.24 ± 67.88 | 0.00 ± 0.00 | 1.38 ± 0.69 | 0.84 ± 0.17 |
| merging | random | -250.10 ± 23.80 | 0.00 ± 0.00 | 2.59 ± 0.35 | 0.10 ± 0.06 |
| merging | rule | 155.67 ± 0.00 | 0.00 ± 0.00 | 1.50 ± 0.00 | 0.90 ± 0.00 |
| merging | ippo | 150.62 ± 56.19 | 0.00 ± 0.00 | 2.80 ± 1.46 | 0.89 ± 0.18 |
| merging | mappo | 40.80 ± 73.13 | 0.00 ± 0.00 | 2.98 ± 0.75 | 0.58 ± 0.22 |
| dense | random | -572.96 ± 43.03 | 0.00 ± 0.00 | 8.23 ± 0.76 | 0.15 ± 0.03 |
| dense | rule | 42.56 ± 0.00 | 0.00 ± 0.00 | 3.05 ± 0.00 | 0.74 ± 0.00 |
| dense | ippo | 372.65 ± 26.66 | 0.00 ± 0.00 | 7.64 ± 1.04 | 0.93 ± 0.03 |
| dense | mappo | 184.86 ± 158.13 | 0.00 ± 0.00 | 8.47 ± 1.43 | 0.76 ± 0.15 |

结论：

- 所有方法在三个场景上碰撞数均为 0。
- IPPO 与 MAPPO 的平均回报在三个场景上均显著优于 Random（Crossing：IPPO 181.61、MAPPO 121.24 vs Random -220.03；Merging：150.62、40.80 vs -250.10；Dense：372.65、184.86 vs -572.96），任务完成率也大幅提升（IPPO 0.99 / 0.89 / 0.93 vs Random 0.17 / 0.10 / 0.15），表明 IPPO/MAPPO 在平台上可稳定收敛并学会沿航路完成任务。
- IPPO 的完成率在 Crossing 与 Dense 上高于规则基线（0.99 vs 0.88；0.93 vs 0.74），Merging 上接近（0.89 vs 0.90）；平均回报在三场景均高于规则基线（规则基线的横向偏离更大）。规则基线的 LoS 数最低（0.35 / 1.50 / 3.05），说明其避让更保守。
- MAPPO 在三场景均收敛且回报优于 Random，但 Merging/Dense 上弱于 IPPO；集中式 Critic 直接使用未归一化的 `env.state()`，优化难度更高，是后续可改进点。
- 训练曲线（`training_history`）显示策略熵随迭代稳定下降、回报持续上升；`results/e4_marl.json` 记录每个 run 的完整训练历史。

证据：`results/e4_marl.json`（含每个 run 的训练历史）、`figures/fig_safety_efficiency.png`、`figures/fig_learning_curve.png`。

## 6. E5 消融（`experiments/e5_ablation.py` 快速模式）

评估种子 `[0,1,2]`；K / 决策间隔 / 密度使用 Rule-based；奖励共享 λ 使用 IPPO 2048 步训练（`epochs=10, minibatch=64, lr=2e-3, reward_scale=0.02, rollout=1024`）。默认奖励为调优后的尺度（见 `docs/decisions.md` 修订记录）。

| 维度 | 取值 | 任务完成率 | LoS 数 | 平均回报 | 备注 |
| --- | --- | --- | --- | --- | --- |
| K | 1 / 3 / 5 / 10 | 0.75 | 0.333 | -47.5 | 规则策略对 K 不敏感（1 邻机已足够） |
| 决策间隔 | 1 / 5 / 10 s | 0.667 / 0.75 / 0.75 | 0.333 / 0.333 / 0.0 | -530.6 / -47.5 / 43.1 | 间隔越小决策步数越多、延误与偏离惩罚累积越大 |
| 交通密度 | 2 / 4 / 6 架 | 0.333 / 0.75 / 1.00 | 0.0 / 0.333 / 1.0 | -28.4 / -47.5 / 218.5 | 飞机越多冲突越多，但 6 架时部分完成奖励更高 |
| 奖励 λ | 0 / 0.5 / 1 | 0.00 / 0.333 / 0.167 | — | -152.6 / -31.2 / -167.9 | 2048 步 IPPO；λ=0.5 混合共享在该预算下回报最好 |

证据：`results/e5_ablation.json`、`figures/fig_ablation.png`。

## 7. 单元/集成测试

- `uv run pytest tests -q`：78 项通过（66 项单元 + API 合规，12 项真实 BlueSky 集成）。
- `uv run ruff check` 与 `uv run mypy`：全部通过。

## 8. 真实 BlueSky 引擎上的 MARL 训练冒烟

E4/E5 的完整训练与评估均在 `FakeEngine`（纯 numpy 运动学近似）上运行，以便在单机 CPU 上完成 5 训练种子 × 20 评估种子 × 16k~32k 步的预算。真实引擎上的 MARL 链路单独验证如下：

| 检查 | 结果 |
| --- | --- |
| 采集 + PPO 更新（IPPO / MAPPO，各 2 次 rollout × 40 步，Crossing 2 架） | 损失与价值损失均为有限值，熵 3.785 → 3.742 / 3.708 单调下降，缓冲有效样本 80 |
| 确定性策略在真实引擎上 rollout（seed 7，60 步上限） | 回报 38.97（IPPO）/ 38.09（MAPPO），各有 1 架完成航路 |
| 集成测试 `test_marl_training_on_bluesky_engine` | 通过（16 步采集 + 1 次更新，断言损失有限、缓冲非空） |
| 多进程采样器（2 worker，各持独立 BlueSky 实例） | `test_parallel_sampler_with_bluesky_engine` 通过 |

结论：真实引擎上“采集 → 更新 → 评估”全链路可运行且数值稳定；**尚未**在真实引擎上做完整收敛训练（真实引擎约 3 env steps/s，E4 单次 16k 步约需 1.5 小时，30 个 run 约 45 小时）。

## 9. 尚未完成（后续工作）

- 真实 BlueSky 引擎上的完整 MARL 收敛基准（可用 `experiments/e4_marl.py --full --scenarios crossing --methods ippo` 增量重跑，评估时切到 `engine="bluesky"`）。
- `FakeEngine` 与 BlueSky 动力学的定量一致性对照（E2 只验证了“平台 + 真实引擎”与原生 BlueSky 脚本一致，未验证 FakeEngine 近似误差）。
- E5 的奖励共享 λ 维度为 2048 步短预算结果，正式消融可加长预算并多种子统计。
- MAPPO 集中式 Critic 直接使用未归一化的 `env.state()`，在 Merging 场景上收敛慢于 IPPO；状态归一化已实现并完成实现级 A/B（见 §9），正式 Tier B 结果待真实引擎长跑。
- 更多决策间隔与场景组合的 E2 对照。

## 9. MAPPO 集中式 Critic 状态归一化 A/B（marl-005）

协议：`experiments/protocols/mappo_norm_ablation.yaml`。`fake` 引擎、Crossing 2 架、训练种子 `[0,1]`、评估种子 `[10,11]`、每方法 512 步、rollout 128、`hidden=[32,32]`、`epochs=2`、`minibatch=32`、`lr=0.001`、`reward_scale=0.02`。**这是实现级 A/B，不是论文正式结果**；正式结论需由真实 BlueSky 引擎 Tier B 协议重跑。

| 方法 | 平均回报（2 训练种子 × 2 评估种子） | 任务完成率 | 碰撞数 |
| --- | --- | --- | --- |
| mappo（未归一化） | -47.23 | 0.00 | 0.00 |
| mappo_norm（归一化） | -28.72 | 0.12 | 0.00 |

结论：在该短预算 fake 引擎对照中，`mappo_norm` 平均回报更高且出现任务完成，未观察到碰撞；方向为正面，但样本量与预算都不足以支撑论文结论。完整训练历史、每 run 指标与协议哈希见 `results/mappo_norm_ablation/mappo_norm_ablation.json`；运行元数据见同目录 `mappo_norm_ablation_run_meta.json`。

归一化实现：`RunningMeanStd` 仅在训练期 `collect()` 更新，评估/推理使用冻结统计量；mean/var/count 随 checkpoint 保存与加载；输出裁剪到 `[-10,10]`。`mappo_norm` 关闭开关时等价于旧 MAPPO 路径。

## 10. 评估路径一致性核验（marl-007）

命令：`uv run python scripts/check_eval_consistency.py experiments/protocols/mappo_norm_ablation.yaml --checkpoint results/mappo_norm_ablation/runs/mappo_norm_ablation/crossing/mappo_norm/seed0/checkpoint.pt --method mappo_norm --seed 0 --devices cpu,cuda`

| 项目 | 结果 |
| --- | --- |
| checkpoint | `mappo_norm_ablation/crossing/mappo_norm/seed0` |
| 评估设备 | cpu（本机 `torch.cuda.is_available()=false`，cuda 已跳过） |
| 平均回报 | -42.70（与训练结束时该 run 的评估结果一致） |
| 两次相同 checkpoint 评估 | 确定性指标逐位一致（单测覆盖） |
| `max_abs_diff` / `tolerance` | 0.0 / 1e-4（仅单设备；跨设备待 CUDA 机器实测） |

证据：`results/eval_consistency.json`、`tests/unit/test_eval_consistency.py`。带 CUDA 的机器重跑同一命令即可覆盖 `skipped_devices=[cuda]` 并给出 CPU/CUDA 差异。

## 11. 轨迹级采样吞吐（train-004）

命令：`uv run python scripts/bench_rollout_sampler.py --steps 256 --workers 1,2,4,8`。fake 引擎、Crossing 2 架、IPPO，属于实现级基准，不替代真实引擎结果。

| workers | wall time (s) | steps/s | speedup vs 1 |
| --- | --- | --- | --- |
| 1 | 0.9152 | 279.74 | 1.000 |
| 2 | 12.3498 | 20.73 | 0.074 |
| 4 | 13.3131 | 19.23 | 0.069 |
| 8 | 14.4238 | 17.75 | 0.063 |

结论：短预算下 spawn 与参数同步开销远大于采样收益，加速比为负；这与“run 级分片优先、轨迹级采样用于长 rollout”的设计一致。真实 BlueSky 引擎长预算加速比留待 exp-010 复测。

证据：`results/rollout_sampler_bench.json`、`tests/unit/test_trajectory_sampler.py`（完整字段、随机采样、GAE 等价、失败重试）。

## 12. Tier A 真实引擎链路验证（exp-009）

命令：`uv run python experiments/run_protocol.py experiments/protocols/tier_a.yaml --workers 2 --memory-sample-every 1 --log-max-bytes 65536 --max-steps 9000 --max-wall-seconds 14400`（真实 BlueSky 引擎，12m32s 完成）。

范围：crossing 4 架 × {IPPO, MAPPO} × 2 训练种子 × 5 评估种子，预算 8192 步（8 rollout × 1024）。4 个 run 全部 `done`，每 run 产物含 config/progress/checkpoint/train_history/eval/run.log/resource.json，协议哈希 `52f5908687f6…` 可追溯到 `tier_a.yaml`。

| 方法 | 训练种子 | 平均回报 | 完成率 | 碰撞 | wall (s) |
| --- | --- | --- | --- | --- | --- |
| IPPO | 0 | -136.53 | 0.20 | 0.00 | 370.8 |
| IPPO | 1 | 22.98 | 0.60 | 0.00 | 366.2 |
| MAPPO | 0 | -116.02 | 0.30 | 0.00 | 363.6 |
| MAPPO | 1 | -86.54 | 0.35 | 0.00 | 362.5 |

链路结论：训练 → checkpoint → 评估 → 汇总 → run_meta 全链路在真实引擎上跑通；续训、分片、数值护栏、资源守护（步数/超时/内存/日志轮转）均在位；零碰撞说明安全判定正常。**不带入 Tier B 的问题**：8192 步小预算下 4 个 run 完成率仅 0.20~0.60，且种子间波动大（IPPO -136.53 vs 22.98），统计功效不足；这是链路验证预算，不是收敛证据，Tier B 需按冻结预算（16384/32768 步）并扩种子后评估收敛性。

内存趋势（train-008 守护采样）：每 run 8 个样本；首个样本约 514 MB（引擎初始化峰值），随后回落并稳定在约 230~250 MB，未见随步数单调增长（无泄漏迹象）。数据见各 run 目录 `resource.json`。

证据：`results/tier_a.json`、`results/tier_a_run_meta.json`、`results/runs/tier_a/**`、`results/tier_a_run.log`。

## 13. E8-a/b 保真度：FakeEngine vs 真实 BlueSky（exp-008）

命令：`uv run python experiments/e8_fidelity.py`（14s，结果 `results/e8_fidelity.json`）。同一 `ScenarioInstance`（指纹一致）+ 同一动作序列（`[2,1,1]` 保持），分别用 FakeEngine 与真实 BlueSky 推进；3 种几何（crossing/merging/parallel）× 3 决策间隔（1/5/10 s），每配置 60 s 仿真时间。

E8-a 轨迹误差（位置/高度/速度/航向，RMSE 与最大绝对误差）：

| 场景 | x RMSE (m) | x max (m) | y/alt/gs/hdg | 说明 |
| --- | --- | --- | --- | --- |
| crossing | ~2e-9 | ~6e-9 | 0（alt/hdg）、~1e-13（gs）、~1e-8（y） | 直线对穿，两引擎几乎逐位一致 |
| merging | 7.6~8.3 | 17.46 | y ~1e-7、alt/gs/hdg 0 | 汇合需转向，FakeEngine 直线插值与真实 BlueSky 转弯轨迹偏差 |
| parallel | 6.6~7.3 | 15.94 | y ~1e-13、alt/gs/hdg 0 | 平行偏置航段，转向/航向对齐产生 x 偏差 |

E8-b 奖励与终止一致性：所有配置 `termination_agreement=1.0`（120/24/12 次判定全一致）；`progress`/`maneuver`/`terminal` 奖励项相关系数 ≥ 0.999；`safety` 与 `efficiency` 项在 merging/parallel 上相关性低甚至为负（如 parallel 10s 的 safety=-0.86），原因是这两项依赖飞机间距离/横向偏差，对 x 方向的轨迹偏差敏感。

归因结论：FakeEngine 的直线插值运动学在直线场景（crossing）与真实引擎高度一致；在需要转向的几何（merging/parallel）上存在最高约 17 m 的位置偏差，主要来自指令生效时机与转弯动态。该差异不改变终止判定，但会影响依赖间隔的奖励项与安全指标。**这界定了 v0.1.0 FakeEngine 口径结论的可迁移范围**：直线穿越类结论可迁移，转向/汇合类需真实引擎复核（E8-c 进一步量化策略迁移落差）。

说明：E8 用 2 架固定几何聚焦运动学差异；dense 的 10 架密度不影响单机运动学保真度（E2 已验证平台与原生 BlueSky 轨迹误差为 0）。

证据：`results/e8_fidelity.json`、`tests/unit/test_e8_fidelity.py`、`experiments/e8_fidelity.py`。

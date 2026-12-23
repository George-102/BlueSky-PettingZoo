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

## 14. Tier B 真实引擎基准摘要（exp-006）

协议：`experiments/protocols/e4_real.yaml`，协议 sha256 `335ab982a308da54c0767e7a2dd15c83b5d0ba0779e8fdc6b2ad9d11e69d5965`，训练种子 `[0, 1, 2]`，评估种子 `0..9`（共 36 个完成 run）。训练预算：crossing 16384、merging 32768、dense 16384 环境步。完整统计表（两级聚合 + Holm 校正 + 效应量）由 `mise run exp:report` 生成于 `results/tables/stats_table.json`、`main_table.csv`。

各方法在真实引擎评估集上的跨训练种子均值：

| 场景 | 方法 | 平均回报 | 任务完成率 | LoS 数 | 碰撞数 | 平均飞行时间 (s) |
| --- | --- | --- | --- | --- | --- | --- |
| crossing | ippo | 99.60 | 0.842 | 1.90 | 0.00 | 279.8 |
| crossing | mappo | -16.27 | 0.533 | 2.00 | 0.00 | 307.9 |
| crossing | rule | 137.95 | 1.000 | 0.00 | 0.00 | 384.1 |
| crossing | random | -262.76 | 0.092 | 1.93 | 0.00 | 115.7 |
| merging | ippo | 73.24 | 0.683 | 2.63 | 0.00 | 182.2 |
| merging | mappo | -32.39 | 0.358 | 3.50 | 0.00 | 153.6 |
| merging | rule | 161.51 | 0.950 | 2.10 | 0.00 | 336.1 |
| merging | random | -228.54 | 0.133 | 3.10 | 0.00 | 101.2 |
| dense | ippo | 374.09 | 0.940 | 7.90 | 0.00 | 183.9 |
| dense | mappo | -91.91 | 0.510 | 8.97 | 0.00 | 325.6 |
| dense | rule | 66.53 | 0.730 | 3.50 | 0.00 | 474.2 |
| dense | random | -577.06 | 0.150 | 9.43 | 0.00 | 154.1 |

统计功效说明：训练种子数 n=3 时配对 Wilcoxon 双侧最小理论 `p_raw=0.25`，Holm 校正后不可能 <0.05，因此显著性表中不显著结果全部如实照报，并附 Cliff's delta、Cohen's dz 与配对 bootstrap 95% CI 供判断效应方向与幅度。

## 15. E7 泛化实验（exp-007）

协议 sha256 `335ab982a308da54c0767e7a2dd15c83b5d0ba0779e8fdc6b2ad9d11e69d5965`；评估引擎 `bluesky`，训练策略为 seed 0（`results/e7_policies`），评估种子 `0..9`，未见评估种子 `10..19`。退化约定：`degradation_pct 正数=性能退化、负数=性能改善（按各指标方向换算）；change_pct 为指标数值 (v-ref)/|ref|*100 的原始带符号变化；ref=0 时两者均为 null`。结果 JSON：`results/e7_generalization.json`，退化百分比表：`results/tables/e7_degradation.csv`，热力图：`figures/fig_generalization_heatmap.png`。

密度维度（n=2/8/12 相对训练密度 n=4）IPPO/Rule/Random 的完成率退化（%）摘要：

| 场景 | 方法 | n=2 | n=8 | n=12 |
| --- | --- | --- | --- | --- |
| crossing | ippo | -17.6% | 52.9% | 84.3% |
| crossing | rule | 10.0% | 28.7% | 68.3% |
| crossing | random | -300.0% | -150.0% | -50.0% |
| merging | ippo | -29.0% | 53.2% | 84.9% |
| merging | rule | 15.8% | 31.6% | 47.4% |
| merging | random | 50.0% | 43.8% | 54.2% |
| dense | ippo | -8.7% | -0.5% | 2.2% |
| dense | rule | -37.0% | -18.2% | -3.9% |
| dense | random | -81.8% | -70.5% | -74.2% |

- **MAPPO 密度泛化单列说明**：MAPPO 集中式 Critic 输入维度依赖 N（1+13·N），而评估仅使用 Actor 的确定性 argmax 动作（Actor 观测维度固定，不随 N 变化），无需 padding/截断；表中已显式标注 `state_dim_mismatch` 与 `handling`，单列于 `density_mappo_table`。
- **未见评估种子（10..19）**：12 个 (scenario, method) 组合全部完成评估，未出现未见种子上失效。以任务完成率计，IPPO 退化百分比分别为 -5.88%（crossing）、-9.68%（merging）、0.0%（dense），MAPPO 为 -15.62%、-10.0%、-84.85%，Rule 为 0.0%、0.0%、+2.74%（负退化代表未见种子上的完成率不低于参考评估种子 0..9 的表现）；Random 因基线完成率极低，相对百分比波动大（如 crossing -300% 对应完成率从约 0.05 升至约 0.20 的绝对变化），不宜按相对值解读。
- **跨决策间隔可比性限制**：`interval_table` 覆盖 dt∈{1, 5, 10} s，每行均带 `comparability_note`（CROSS_INTERVAL_NOTE）明确标注：不同决策间隔下回报累计步数与折扣步数不同，跨间隔回报的绝对值不可直接比较，仅作参考，泛化主结论以任务完成率/LoS 为准。
- **几何扰动**：通过 `jitter_scale`（2.0、3.0 倍放大进入时刻、速度、高度与航路旋转随机化幅度，默认 1.0 时场景指纹与原版逐位一致，`exp:determinism` 已验证 `60dd248224347abe` 不变）实现真实的几何扰动维度。

## 16. E8-c sim-to-real 策略迁移（exp-011）

- 对照：A 组在 FakeEngine 上按 Tier B 同预算/同超参训练（`experiments/protocols/e8c_fake.yaml`，sha256 `8cd5adbd1bd99a9d1d8702b2754cdb5a17bdd8933f92aae0d69f75e5134a0fb6`）；B 组在真实引擎上训练（`experiments/protocols/e4_real.yaml`，sha256 `335ab982a308da54c0767e7a2dd15c83b5d0ba0779e8fdc6b2ad9d11e69d5965`）。两组在**同一个真实 BlueSky 引擎评估集**（训练种子 0/1/2，评估种子 [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]）上比较。
- 落差定义：`abs_gap = mean(A组在真实引擎指标) - mean(B组在真实引擎指标)`（正号表示 Fake 训练策略在该指标上高于真实训练策略；对完成率/回报为正向差，对 LoS 则需结合方向理解），`rel_gap = abs_gap / |real_mean|`；95% CI 为跨 3 个训练种子 stage1 差值的固定种子（seed=0, n_boot=10000）bootstrap 百分位区间，配对单位为 `train_seed`。
- **A 组 checkpoint 重建口径（重要）**：v0.1.0 的 Windows `checkpoint.pt` 未随仓库归档（仅结果 JSON 在库），本实验 A 组策略是在本地 Linux CPU 上按同一 `e8c_fake.yaml` 协议、同一训练种子（`mise run exp:e8c:train`，18/18 done）重新训练的 checkpoint。由于 BLAS/OMP 线程浮点归约顺序差异会被 PPO 混沌训练轨迹放大，本地重建 checkpoint 与丢失的原 Windows checkpoint 不逐位一致（`results/e8c_fake.json` 重训前后均值存在差异），因此 E8-c 数字代表的是**本地自洽 A/B 口径**（两组同机、同评估种子、同真实引擎评估），而非与丢失的 v0.1.0 checkpoint 的逐位对照。
- 完成情况：`18/18` 组评估成功（`results/e8c_sim2real.json`、`results/tables/e8c_sim2real.csv`、图 `figures/fig_sim2real_gap.png`）。

| 组 (场景/方法) | 指标 | A组均值 (Fake训练) | B组均值 (真实训练) | 绝对差 abs_gap [95% CI] |
| --- | --- | --- | --- | --- |
| crossing/ippo | 完成率 | 0.9583 | 0.8417 | +0.1167 [-0.0250, +0.3250] |
| crossing/ippo | LoS | 1.8667 | 1.9000 | -0.0333 [-0.9000, +0.4000] |
| crossing/ippo | 回报 | 165.9235 | 99.5955 | +66.3280 [-4.8956, +163.7152] |
| crossing/mappo | 完成率 | 0.8500 | 0.5333 | +0.3167 [+0.0000, +0.6000] |
| crossing/mappo | LoS | 2.4667 | 2.0000 | +0.4667 [-1.0000, +1.3000] |
| crossing/mappo | 回报 | 100.0462 | -16.2704 | +116.3165 [-18.6820, +251.0984] |
| dense/ippo | 完成率 | 0.9567 | 0.9400 | +0.0167 [-0.0100, +0.0400] |
| dense/ippo | LoS | 7.7333 | 7.9000 | -0.1667 [-1.4000, +2.1000] |
| dense/ippo | 回报 | 387.2847 | 374.0883 | +13.1964 [-14.1807, +51.9222] |
| dense/mappo | 完成率 | 0.6800 | 0.5100 | +0.1700 [-0.0800, +0.5200] |
| dense/mappo | LoS | 7.7000 | 8.9667 | -1.2667 [-3.5000, +1.3000] |
| dense/mappo | 回报 | 82.7823 | -91.9124 | +174.6946 [-99.0133, +551.9708] |
| merging/ippo | 完成率 | 0.9250 | 0.6833 | +0.2417 [+0.1500, +0.3250] |
| merging/ippo | LoS | 2.4333 | 2.6333 | -0.2000 [-0.9000, +0.7000] |
| merging/ippo | 回报 | 159.1442 | 73.2367 | +85.9075 [+11.9538, +138.2353] |
| merging/mappo | 完成率 | 0.3417 | 0.3583 | -0.0167 [-0.4250, +0.2000] |
| merging/mappo | LoS | 3.0667 | 3.5000 | -0.4333 [-2.2000, +0.6000] |
| merging/mappo | 回报 | -54.7699 | -32.3928 | -22.3770 [-129.1949, +59.2051] |

### 16.1 哪些 v0.1.0（FakeEngine 口径，`results/e4_marl.json`）结论可迁移到真实引擎

1. **方法排序的主格局可迁移**：在真实引擎与 FakeEngine 中，IPPO 在三个场景的任务完成率与平均回报上均稳定高于 MAPPO，且二者均稳定高于 Random（例如真实引擎完成率：crossing IPPO 0.842 / MAPPO 0.533 / Random 0.092；dense 0.940 / 0.510 / 0.150；merging 0.683 / 0.358 / 0.133）。“IPPO 在固定预算下样本效率优于 MAPPO”的定性结论可迁移。
2. **Random 基线弱基线性质可迁移**：Random 完成率均仅约 0.09~0.15、回报强负（-228 ~ -577），RL 策略（至少 IPPO）显著优于 Random 的结论稳健。
3. **LoS 密度场景主导性与零碰撞可迁移**：dense 场景 LoS 数在两口径下均为每回合约 7.6~9.4 次，显著高于 crossing（约 1.4~1.9）与 merging（约 2.1~3.5）；两种引擎下各方法碰撞数均为 0（LoS 未升级为碰撞）。
4. **部分策略的 sim-to-real 直接迁移性可迁移**：FakeEngine 训练的 IPPO 直接在真实引擎评估时，在 dense 上完成率差仅 +0.0167（CI [-0.01, 0.04] 跨 0）、LoS 差 -0.167、回报差 +13.2（CI 跨 0），几乎无迁移损失；crossing/merging 的 IPPO LoS 差也都很小（-0.033 / -0.200，CI 均跨 0）。

### 16.2 哪些 v0.1.0 结论不可迁移（必须改用真实引擎结论）

1. **RL 相对 Rule 基线的优势结论不可迁移（发生反转）**：FakeEngine v0.1.0 中 IPPO 在 crossing 的完成率（0.99 vs 0.875）与回报（181.6 vs 1.87）大幅优于 Rule；但在真实引擎上 Rule 在 crossing 取得完成率 1.00、LoS 0.0、回报 137.95，全面优于 IPPO（完成率 0.842、LoS 1.9、回报 99.60）；merging 中 Rule 完成率 0.95 也高于 IPPO 0.683（dense 中 IPPO 0.94 高于 Rule 0.73）。这是仿真口径到真实引擎最实质的结论差异。
2. **绝对完成率、回报水平与 MAPPO 回报符号不可迁移**：真实训练 IPPO 完成率低于 v0.1.0 FakeEngine IPPO（crossing 0.99→0.842，merging 0.893→0.683）；真实训练 MAPPO 三场景平均回报全部转为负值（-16.27 / -91.91 / -32.39），而 v0.1.0 中 MAPPO 回报全为正（121.2 / 184.9 / 40.8）。
3. **跨决策间隔回报绝对值与近零基线的相对落差不可迁移/不可直接解读**：当 real 基线均值接近 0 或为负（如 merging 回报、LoS 数）时，`rel_gap` 出现数值爆炸或符号翻转（如 merging/ippo 回报 `rel_gap_mean=816.7`）。论文与结论中跨策略/跨引擎比较应以**绝对差（尤其完成率百分点差）为主、相对差为辅并附基线均值**，Fig. `fig_sim2real_gap` 因此默认绘制完成率绝对差。
4. **Sim-to-real 落差的一致性（统一“有损失”或“无损失”）不可一概而论**：完成率绝对差在 6 个组中有 4 组的 95% CI 跨过 0，但 crossing/mappo（+0.317，CI 下界触及 0.0）与 merging/ippo（+0.242，CI [0.15, 0.325]）提示 Fake 训练策略在部分场景/方法上确有正向迁移落差；同时 n=3 下百分位 bootstrap CI 分位数粗糙、分辨率有限，不能据此做强统计显著性断言，需结合效应方向与更多种子验证。

## 17. 论文附录复现清单实跑验证（paper-003）

- **冒烟链路**：`mise run exp:smoke`（FakeEngine 6/6 步，`SMOKE_OK`；覆盖协议校验、训练、模拟中断、续训、评估与 `run_meta`，产物写入 gitignored `results/smoke/`）。
- **隔离目录完整 Tier A 复跑**：按论文附录 C.3 命令与 `docs/reproducibility.md` §6.2 清单，在独立目录 `/tmp/bpz_tier_a_verify` 执行：
  ```bash
  uv run python experiments/run_protocol.py experiments/protocols/tier_a.yaml \
    --device cpu --workers 2 --resume --out /tmp/bpz_tier_a_verify/tier_a.json \
    --run-root /tmp/bpz_tier_a_verify --memory-sample-every 1 \
    --max-steps 9000 --max-wall-seconds 14400
  ```
  退出码 `0`（`TIER_A_EXIT=0`），汇总 `protocol_sha256=52f5908687f6af231263874ca784df70bc28a0325ca81bd989f67577f3540a64` 与归档 `results/tier_a.json` 完全一致；4 个 run 均完成 8192 环境步，碰撞数均为 0。

| 场景 / 方法 / 种子 | 墙钟 (s) | 完成率 | 平均回报 |
| --- | ---: | ---: | ---: |
| crossing / ippo / 0 | 1443.2 | 0.45 | -38.03 |
| crossing / ippo / 1 | 1450.7 | 0.60 | -19.42 |
| crossing / mappo / 0 | 1501.7 | 0.25 | -112.92 |
| crossing / mappo / 1 | 1542.3 | 0.60 | 4.68 |

- **复现口径说明**：本次隔离复跑证明附录命令与新机器目录隔离路径可执行且步数/协议哈希一致；由于跨进程 PPO/MAPPO 训练受 BLAS/OMP 浮点归约顺序影响，训练轨迹与归档 `results/tier_a.json` 不逐位一致（如 crossing/ippo/seed0 完成率 0.45 vs 归档 0.20），与论文附录 C.5 和 `docs/reproducibility.md` §7 的确定性边界一致。逐位一致性由 `mise run exp:determinism`（引擎状态与动作重放容差 0.0）与同机同 checkpoint 评估（`rtol=1e-6, atol=1e-9`）单独保证。

## 18. 一键复现入口与确定性对比实跑（repro-001）

- **入口**：`mise run reproduce` 依次执行 `mise run init`（依赖同步 + ruff/mypy/unit/api 验证）→ `mise run exp:smoke`（FakeEngine 6/6 步）→ `mise run exp:report`（84 行统计表、126 组显著性比较、11 张图）→ `mise run stats:verify`（959 宏、513 处正文引用、table 重算一致）→ `mise run paper:repro:check`（12 协议、15 命令三向一致）→ `uv run python scripts/reproduce.py --run-check`（真实引擎确定性复跑与归档基线逐项比对）。
- **对比契约**：`scripts/reproduce.py` 以显式白名单 `DETERMINISTIC_METRICS`（16 项）逐项比对归档 `results/determinism.json` 与本次 `results/determinism_repro.json`；数值容差全部为 `0.0`（引擎状态推进与动作重放逐位一致），非数值字段要求精确相等；`wall_time_s` 与 `env` 明确排除并写入 `results/repro_report.json` 的 `excluded_metrics` 与原因。容差声明 `tolerances`、逐项 `comparisons` 与 `failed` 均写入该报告 JSON。
- **干净 clone 实测**：在 `/tmp/bpz_clean_clone` 从 `origin/phase2-real-engine` 提交 `cf33613` 独立 `git clone`（CPU-only，无 CUDA），实跑 `mise run reproduce` 退出码 `0`（`CLEAN_REPRO_EXIT=0`，日志 `/tmp/bpz_clean_reproduce.log`）：`init` 148.36 s、`SMOKE_OK`、`报表完成 84 行 / 84 格一致`、`论文数字校验通过`、`复现清单同步校验通过`、`REPRODUCE_DETERMINISM_OK: 16 项确定性指标逐项一致`，clone 工作树 `git status --short` 为空。
- **跨环境一致性**：归档基线来自 Windows Python 3.12.16，干净 clone 与本机复跑均为 Linux Python 3.15.3；三者在 `reset_same_env_max_abs_diff`、`two_run_max_abs_diff`、`two_run_returns_max_abs_diff`、`replay_max_abs_diff_xy`、`replay_sim_time_abs_diff` 上均为 `0.0`，场景指纹 `60dd248224347abe` 一致。墙钟 11.35 s（基线）vs 8.86 s（clone）按契约排除。
- **最终提交复核**：在含 `exp-012` 与论文 E5.2 的最终提交 `b683976` 上重新独立 `git clone` 到 `/tmp/bpz_clean_clone`，执行 `mise run reproduce && mise run paper:build` 退出码 `0`（`FINAL_CLEAN_EXIT=0`，日志 `/tmp/bpz_final_clean.log`）：`init` 84.78 s、`SMOKE_OK`、84 行报表 / 84 格一致、987 宏 / 540 处正文引用、12 协议 / 15 命令、16 项确定性指标逐项一致、PDF 17 页 `missing_chars=0`（1611505 字节）。重建 PDF 与仓库 PDF 的 `pdftotext -raw` 文本逐字一致（34370 字符），二进制差异仅限 PDF 元数据/时间戳，不影响内容可复现性。

## 19. exp-012 正式预算双维消融（真实引擎 + FakeEngine 同预算对照）

- **设计**：奖励共享 $\lambda\in\{0,0.5,1\}$ 与决策间隔 $dt\in\{1,5,10\}$ s 两维度独立扫描（非全交叉），沿用 Tier B 预算（Crossing/Dense 16384、Merging 32768 环境步）、IPPO/MAPPO 超参、3 训练种子（0/1/2）× 10 评估种子（0..9）；$\lambda=0$ 与 $dt=5$ s 直接复用 `e4_real.yaml`（real）与 `e8c_fake.yaml`（fake）已完成 run，另 8 个非参考点（4 real + 4 fake，各 18 runs）均由 `experiments/e12_ablation.py --train-real --train-fake` 实跑完成。全部 10 个协议 `load_protocol(...).sha256()` 与 `results/e12_ablation.json` 中记录一致。
- **产物**：`results/e12_ablation.json`、`results/tables/e12_ablation.csv`（360 行：2 维 × 2 侧 × 3 取值 × 6 组 × 5 指标，`n_train_seeds=3`）、`results/tables/e12_ablation_table.json`、`figures/fig_exp012_reward_lambda.png`、`figures/fig_exp012_decision_interval.png`；统计为两级聚合（训练种子内评估种子均值 → 跨训练种子均值±标准差），配对差值按 `train_seed` 配对并给固定种子 bootstrap 95% CI。报告 `notes` 显式给出 $n=3$ 功效限制、跨间隔回报不可比与 Dense `spacing=2*decision_interval` 耦合说明。
- **报告阶段两处校验修复（TDD，未弱化门禁）**：（1）`validate_point_runs` 原先把 `random`/`rule` 非训练基线也按 `done_steps == spec.train_steps` 校验，而 `runner.py` 对基线 `done_steps` 恒为 0；改为训练方法须等于预算、基线须为 0，双向篡改均拒绝。（2）报告配对组合原从参考点 `e4_real` 推导，含参考点独有的 `random`/`rule`，导致非参考点无对应 run 而空均值；新增 `common_scenarios_methods` 取所有点/引擎侧共同的 `(scenario, method)` 交集（仅 IPPO/MAPPO），并保留缺失组合与种子不对齐的显式报错。
- **6 组（场景×方法）平均完成率（真实引擎 / FakeEngine）**：

| 维度 | 取值 | 真实引擎均值 | FakeEngine 均值 |
| --- | --- | ---: | ---: |
| 奖励共享 $\lambda$ | 0 | 0.644 | 0.866 |
| 奖励共享 $\lambda$ | 0.5 | 0.437 | 0.645 |
| 奖励共享 $\lambda$ | 1 | 0.167 | 0.206 |
| 决策间隔 (s) | 1 | 0.159 | 0.181 |
| 决策间隔 (s) | 5 | 0.644 | 0.866 |
| 决策间隔 (s) | 10 | 0.634 | 0.700 |

- **结论与口径差异解释**：（1）$\lambda$ 增大在真实引擎上单调降低完成率，FakeEngine 同预算对照亦单调下降，完成率配对差值方向一致 11/12，说明 E5 中“$\lambda$ 平坦”是 2048 步欠拟合假象，该奖励结构下共享项削弱个体航迹优化，且该效应不依赖引擎保真度。（2）$dt=5$ s 与 $10$ s 显著优于 $1$ s，两口径完成率配对差值方向一致 12/12，但 $1$ s 高频决策失败同时受 Dense `spacing=2*dt` 耦合影响，跨间隔回报绝对值不可比。（3）两维度所有点最大碰撞数均为 0.000（LoS 未升级为碰撞）；LoS 在 Dense 决策间隔维度 real-vs-fake 方向分歧（0/2 同向），提示 FakeEngine 简化动力学低估高密度拥堵安全差异。论文 E5.2 小节与 `paper_extra_tables.json`（新增 28 个 `\BpzFormal...` 宏）已同步这些正式结果，取代旧 E5 短预算的 $\lambda$ 假设。



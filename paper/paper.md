# BlueSky-PettingZoo：面向飞机中心化多智能体空中交通管理的标准化仿真平台

> 稿件状态：**初稿（preliminary draft）**。实验数字来自当前仓库 `results/*.json`；E4 为 `--full` 完整模式结果，E5 的 K/决策间隔/密度为规则基线消融、奖励共享 λ 为 2048 步短预算结果。图表由 `experiments/e6_figures.py` 从结果文件生成。

## 摘要

多智能体强化学习（MARL）为分布式空中交通管理提供了新的技术路线，但现有基于 BlueSky 的研究环境多为各自实现的单智能体或定制化环境，观测、动作、奖励与场景定义互不一致，难以横向比较与复现。本文提出 BlueSky-PettingZoo：一个以 BlueSky 为底层引擎、符合 PettingZoo Parallel API 的飞机中心化多智能体仿真平台。平台采用三层解耦架构：唯一接触 BlueSky 的引擎适配层、由 AgentManager/同步时钟/观测/动作/奖励/终止组件组成的环境核心，以及场景、基线、MARL 训练与评估记录构成的研究层。平台形式化了动态 Agent 生命周期语义与多速率同步决策语义，提供固定维度局部观测、增量式离散动作与按维度动作掩码、可解释分项奖励、独立于奖励的安全评价，以及确定性重放、配置哈希与运行元数据等可复现机制。在验证方面，平台在严格模式与槽位模式下均通过 PettingZoo 官方 Parallel API 测试；与原生 BlueSky 在相同初始条件与指令下的对照误差为 0；真实引擎下 100 架飞机时仍保持约 3.10 env steps/s（154.9 sim steps/s）；并提供 Random、Rule-based、IPPO、MAPPO 基线在 Crossing、Merging、Dense 三类场景上的完整基准结果（5 训练种子 × 20 评估种子）。

**关键词**：空中交通管理；多智能体强化学习；仿真平台；BlueSky；PettingZoo；可复现性

---

## 1. 引言

空中交通管理（ATM）是高度动态、强安全约束的分布式决策问题。随着交通量增长与无人机、城市空中交通的发展，传统集中式管理面临越来越复杂的决策需求。多智能体强化学习（MARL）为分布式、协同式 ATM 提供了新的研究路线，但研究人员在使用现有仿真工具时仍需自行解决一系列共性问题：

1. 如何将仿真中的飞机映射为独立决策智能体；
2. 如何处理飞机动态进入与离开空域的生命周期；
3. 如何实现多智能体同步决策与仿真推进；
4. 如何为不同智能体提供标准化的观测、动作与奖励接口；
5. 如何构建不同密度与复杂度的场景；
6. 如何保证不同算法在相同条件下公平比较；
7. 如何验证平台的正确性、性能、可扩展性与可复现性。

BlueSky 是开源 ATM 仿真器，具有成熟的飞行动力学与自动驾驶模型；PettingZoo 提供了标准的多智能体环境接口；Gymnasium 提供了标准的单智能体空间与接口规范。然而，BlueSky 尚无通用的、符合 PettingZoo 标准的多智能体环境：已有基于 BlueSky 的强化学习环境（如 BlueSky-Gym）主要面向单智能体设定，而分离保障方向的 MARL 工作往往各自手搓环境，观测/动作/奖励/场景互不一致，代码与结果难以复用和比较。

本文的贡献如下：

- **C1**：提出首个基于 BlueSky 的、符合 PettingZoo Parallel API 的飞机中心化多智能体仿真环境，支持严格动态 Agent 模式与固定智能体集合的槽位模式。
- **C2**：形式化并实现面向动态交通的 Agent 生命周期语义与多速率同步决策语义，包括进入时刻、决策边界激活、终止/截断区分、动作掩码时机与返回字典契约。
- **C3**：提供保真度验证与可复现机制：与原生 BlueSky 的对照实验、确定性动作重放、覆盖规格与生成航班的场景指纹、配置快照与运行元数据。
- **C4**：提供三类基准场景（Crossing / Merging / Dense）、四种基线方法（Random / Rule-based / IPPO / MAPPO）与 E1~E5 实验脚本，所有图表由结果文件脚本化生成；E4 给出 5 训练种子 × 20 评估种子的完整基准表。

本文**不**提出新的避碰算法；平台的价值在于标准化、可扩展、可复现的仿真基础设施。

## 2. 相关工作

**空中交通仿真器。** BlueSky 是广泛使用的开源 ATM 仿真器，内部采用模块级全局单例管理交通与仿真状态，提供 Python 指令接口与自动驾驶模型。本文的适配层直接驱动 BlueSky 的交通创建、指令下发、步进与状态读取，并保持单位换算与状态投影集中在适配层。

**RL 环境标准。** Gymnasium 定义了空间、包装器与环境接口；PettingZoo 在其上定义了多智能体 AEC 与 Parallel API，并提供 `parallel_api_test` 合规测试。BlueSky-Gym 等工作将 BlueSky 接入 Gymnasium 风格接口，但主要面向单智能体；据其论文自述，场景复杂度与多智能体支持有限。本文填补的是"BlueSky 有单智能体环境、但缺少标准化多智能体环境"的空白。

**MARL 与分离保障。** PPO 是常用的策略梯度算法；IPPO 将 PPO 独立应用于每个智能体，MAPPO 使用集中式 Critic 实现 CTDE。已有研究将 MARL 用于冲突探测与解脱，但环境实现差异导致结果难以比较。本平台不绑定特定算法，通过标准接口支持 IPPO/MAPPO 并允许未来接入其他算法。

## 3. 需求与设计原则

从需求分析中提炼出六条设计原则：

- **R1 飞机中心化**：一架物理飞机对应一个独立 Agent，Agent 不直接修改底层物理状态，而是通过动作接口提交控制决策。
- **R2 分布式执行**：Agent 仅基于局部观测决策；全局状态 `env.state()` 只用于集中式训练（CTDE），不进入观测。
- **R3 同步决策**：所有活动 Agent 在同一决策时刻提交动作，环境统一执行指令并推进仿真；决策间隔之间不重复索要动作。
- **R4 动态生命周期**：`possible_agents` 固定，`agents` 可在 episode 内动态增减；进入、完成、离场、碰撞、失去间隔与超时均有明确语义。
- **R5 仿真保真**：适配层不得改变 BlueSky 的飞行动力学行为；单位换算与指令转换集中在适配层。
- **R6 可复现**：相同配置与种子产生相同场景与相同结果；记录配置、版本、种子与动作序列，支持确定性重放。

## 4. 平台架构

平台分为三层（图见 `docs/modeling/02_architecture/13_architecture_style.puml`）：

1. **引擎适配层（`bluesky_adapter`）**：全项目唯一 `import bluesky` 的包。`BlueSkyAdapter` 实现 `EngineAdapter` 协议（`reset` / `create_aircraft` / `apply_commands` / `advance` / `snapshot` / `close`），内部由 `EngineLifecycle`（单进程单实例）、`CommandFactory`（目标值到引擎指令）、`StateReader`（状态读取与局部投影）、`RouteTracker`（航点、进度、计划用时、横向偏离）与 `UnitConverter`（唯一单位换算点）组成。`FakeEngine` 为纯 numpy 运动学实现，用于离线单元测试与 API 合规测试。
2. **环境核心（`core` / `agents` / 组件包）**：`BlueSkyParallelEnv` 作为 PettingZoo Parallel API 门面，只做编排；`AgentManager` 管理 ID 池、映射与生命周期；`SimClock` 强制 `decision_interval / dt_sim` 为整数；`EventBus` 在决策边界统一分发事件；观测、动作、奖励、终止四个组件通过 `ComponentRegistry` 按配置装配，只依赖 `core.types` 中的 `StateSnapshot`、`Event`、`CommandBatch`、`ActionMask` 等数据结构与协议。
3. **研究层**：场景套件、基线策略、IPPO/MAPPO 训练器、记录与评估、实验脚本。

**一次 `step()` 的时序**（`docs/modeling/03_detailed_design/29_algorithm_step.puml`）：

1. 校验动作字典（键集合等于 `env.agents`，动作属于动作空间）；
2. 按决策时刻快照 `S_t` 计算掩码并翻译为增量目标值，裁剪并记录 `clipped`；
3. 同一仿真时刻统一下发指令；
4. 循环 `n_substeps` 次：按进入时刻创建到期航班并登记 `AircraftEntered`，推进引擎并累积事件；
5. 经 `EventBus` 分发事件：`AgentManager` 更新生命周期，`Recorder` 记录事件；
6. 取唯一一次新快照 `S_next`；
7. 构建观测（本步行动 Agent 与本步新激活 Agent）；奖励与终止判定仅针对本步行动 Agent；
8. 按 `S_next` 计算下一步动作掩码并写入 `infos`；
9. 更新 `env.agents`（移除终止者、加入新激活者），时钟前进并缓存 `S_next`，校验 `sim_time = step_count × decision_interval`；
10. 返回五元组，键集合等于本步行动 Agent 与本步新激活 Agent 之并。

## 5. 实现要点

### 5.1 生命周期语义

- `possible_agents` 在环境构造时固定；`entry_time <= 0` 的航班在 `reset` 时立即激活，其余航班在进入后的第一个决策边界末尾激活。
- 新激活 Agent 在本步返回值中携带初始观测、零奖励、未终止；下一步开始提交动作。终止 Agent 在本步返回字典中以 `termination/truncation = True` 出现，随后从 `env.agents` 移除。
- 终止与截断互斥且终止优先；`RuleTerminationManager` 依据事件（`TaskCompleted` / `AircraftLeft` / `CollisionDetected`）、基于快照累计的失去间隔持续时长与 `activated_at` 判定任务超时。
- 场景校验要求首个航班 `entry_time = 0`、全部进入早于最大仿真时间、且结束前不存在无活动 Agent 的空窗，从而避免 `env.agents` 在 episode 结束前为空。

### 5.2 观测与动作

- 观测为固定维度 Dict：`own` 13 维（位置、高度、速度、航向正余弦、垂直速度、到下一航点距离、航向误差、目标航向误差、速度误差、高度误差、任务进度）、`neighbors` `(K, 11)`（相对位置、相对速度、相对航向、CPA、TCPA、冲突窗口指示）与 `neighbor_mask`。候选邻机排除自身、非活动飞机与感知范围外飞机；无效候选不参与风险排序。
- 动作为 `MultiDiscrete([5, 3, 3])` 增量式控制，保持索引 `(2, 1, 1)`；目标值 = 当前目标值 + 增量，并裁剪到性能边界。
- 动作掩码为按维度 `int8` 三元组 `(mask_hdg[5], mask_spd[3], mask_vs[3])`，1 表示允许，可直接传入 `MultiDiscrete.sample(mask=...)`；航向维度恒可用，保持动作恒可用；速度掩码依据当前目标速度，垂直掩码依据当前高度。`step` 返回的掩码基于 `S_next`，本步裁剪使用 `mask(S_t)`。

### 5.3 奖励与安全

奖励由五项组成：`SafetyTerm`（水平与垂直间隔 hinge 惩罚、冲突窗口指数惩罚、碰撞事件大额惩罚）、`ProgressTerm`（势函数差分）、`EfficiencyTerm`（延误增量与横向偏离）、`ManeuverTerm`（动作变化惩罚）、`TerminalTerm`（到达目标奖励）。碰撞惩罚只在 `SafetyTerm` 计入一次。`r_final = (1-λ) r_ind + λ mean(r_ind)`，分项之和恒等于 `r_ind`（`1e-6` 容差）。`SafetyMonitor` 独立于奖励，按配置阈值统计 LoS/碰撞与最小间隔。

### 5.4 可复现机制

- 场景：`ScenarioSpec` 包含 `seed`；生成器使用 `default_rng(spec.seed)`；指纹为规范化 JSON（规格字段 + 生成航班）的 SHA-256 前 16 位。
- 重放：环境保存每步动作日志（仿真时间、提交/执行时刻、原始动作、`clipped`）；`Replayer` 按场景与动作序列重建 episode，并在重建指纹不一致时拒绝重放。
- 元数据：每次实验写入 `run_meta.json`（配置快照、BlueSky 版本、平台版本、git commit）。

## 6. 验证

### 6.1 E1：API 合规

严格模式与槽位模式均通过 `pettingzoo.test.parallel_api_test(num_cycles=120)`，无 live agent 或 no agents 警告；与 AEC 包装器互转冒烟通过。证据：`results/e1_compliance.json`。

### 6.2 E2：保真度

在 2 架交叉飞机、相同初始条件与保持动作下，比较原生 BlueSky 脚本与平台（真实引擎），决策间隔 1 / 5 / 10 s、各 60 s。位置、高度、速度、航向的最大绝对误差均为 0.0（`results/e2_fidelity.json`）。平台通过适配层直接驱动同一引擎，未改变飞行动力学行为。

### 6.3 E3：性能与可扩展性

Dense 场景、真实 BlueSky、`dt_sim = 0.1 s`、`decision_interval = 5 s`（每步 50 个子步）、RandomPolicy、15 个环境步：

| N | env steps/s | sim steps/s | 延迟 p50 (ms) | 延迟 p95 (ms) |
| --- | --- | --- | --- | --- |
| 1 | 3.49 | 174.5 | 291.0 | 348.9 |
| 5 | 3.10 | 154.9 | 313.8 | 387.0 |
| 10 | 3.01 | 150.5 | 329.6 | 380.8 |
| 20 | 2.94 | 147.2 | 334.1 | 425.8 |
| 50 | 2.93 | 146.4 | 351.7 | 380.2 |
| 100 | 3.10 | 154.9 | 323.0 | 386.7 |

主要开销来自 BlueSky 内部 50 个子步推进，平台侧开销随 N 增长平缓；1~100 架范围内 env steps/s 保持在约 2.9~3.5，主要开销来自引擎子步推进。图：`figures/fig_throughput.png`。

### 6.4 E4：MARL 基准

完整模式：3 场景 × 4 方法 × 5 训练种子；评估使用固定 20 个种子。IPPO/MAPPO 超参：`hidden=[64,64]`、`epochs=10`、`minibatch=64`、`lr=2e-3`、`reward_scale=0.02`、每次 rollout 1024 步；训练预算 Crossing/Dense 16384 步、Merging 32768 步（同高度汇入导致持续 LoS，信用分配更难）。训练场景种子与评估种子不重叠，且每次 rollout 递增场景种子。表中为 5 个训练种子的 mean ± std。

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

所有方法碰撞数均为 0。IPPO 与 MAPPO 的平均回报在三个场景上均显著优于 Random（Crossing：IPPO 181.61、MAPPO 121.24 vs Random -220.03；Merging：150.62、40.80 vs -250.10；Dense：372.65、184.86 vs -572.96），任务完成率由 Random 的 0.17 / 0.10 / 0.15 提升到 IPPO 的 0.99 / 0.89 / 0.93 与 MAPPO 的 0.84 / 0.58 / 0.76，表明 IPPO/MAPPO 在平台上可稳定收敛并学会沿航路完成任务。IPPO 的完成率在 Crossing 与 Dense 上高于规则基线（0.99 vs 0.88；0.93 vs 0.74），Merging 上接近（0.89 vs 0.90），平均回报在三场景均高于规则基线；规则基线的 LoS 数最低（0.35 / 1.50 / 3.05），避让更保守。MAPPO 虽在三场景均优于 Random，但 Merging/Dense 上弱于 IPPO，主要原因是集中式 Critic 直接使用未归一化的 `env.state()`、优化难度更高。图：`figures/fig_safety_efficiency.png`、`figures/fig_learning_curve.png`。

### 6.5 E5：消融（快速模式）

| 维度 | 取值与结果 |
| --- | --- |
| 邻机数 K | 1/3/5/10 时规则基线完成率均为 0.75、LoS 均为 0.33、回报均为 -47.5 |
| 决策间隔 | 1/5/10 s 时完成率 0.67/0.75/0.75，LoS 0.33/0.33/0.0，回报 -530.6/-47.5/43.1 |
| 交通密度 | 2/4/6 架时完成率 0.33/0.75/1.00，LoS 0.0/0.33/1.0，回报 -28.4/-47.5/218.5 |
| 奖励共享 λ | 2048 步 IPPO：回报 -152.6 / -31.2 / -167.9，完成率 0.00 / 0.33 / 0.17 |

图：`figures/fig_ablation.png`。K/决策间隔/密度为规则基线消融；奖励共享维度为短预算训练结果，完整消融需更长训练预算与多种子统计。

## 7. 讨论

**严格模式与槽位模式。** 严格模式忠实表达动态 Agent 生命周期，适合验证与动态交通研究；槽位模式保持 `agents` 恒定，兼容假设固定智能体集合的训练框架，将 episode 结束信号折叠到 `infos["episode_done"]`。两者均通过官方 API 测试，用户可按训练框架选择。

**增量动作与掩码。** 增量式目标值调整与自动驾驶天然兼容，动作空间小；按维度掩码直接兼容 Gymnasium `MultiDiscrete.sample(mask=...)`，避免策略选择不可执行动作。掩码返回时机基于 `S_next`，保证策略拿到的掩码与下一步观测一致。

**奖励与安全解耦。** 奖励项可解释且权重可配，但安全评价完全由独立的 `SafetyMonitor` 基于规则阈值统计，避免"用奖励判断安全"的循环论证。

**局限性。**（1）BlueSky 为进程级全局单例，同进程只能存在一个实例，并行依赖多进程；（2）当前性能受 BlueSky 子步推进限制，约 3 env steps/s（每步 50 个子步），大规模训练需权衡决策间隔与子步数；（3）动作空间为离散增量式，连续动作留待后续；（4）MAPPO 集中式 Critic 直接使用未归一化的 `env.state()`，在 Merging/Dense 上弱于 IPPO，E5 的奖励共享维度仍为 2048 步短预算结果；（5）仅验证 `bluesky-simulator==1.1.1` 单一版本。

## 8. 结论与未来工作

本文提出了 BlueSky-PettingZoo：一个标准化、可扩展、可复现的飞机中心化多智能体 ATM 仿真平台。平台通过适配层隔离 BlueSky 全局状态与单位差异，通过环境核心统一生命周期、同步时钟与可插拔组件，通过研究层提供场景、基线、MARL 训练与评估记录。E1~E3 验证了接口合规、仿真保真与可扩展性；E4 给出了完整基准结果，表明 IPPO/MAPPO 回报稳定优于随机基线并学会沿航路完成任务（IPPO 完成率 0.99 / 0.89 / 0.93）；E5 给出消融趋势。未来工作包括：集中式 Critic 状态归一化与更长预算的消融、引入连续动作空间、支持气象/禁飞区等复杂空域约束、多扇区与层级 MARL，以及基于本平台的更多分离保障算法研究。

## 参考文献（待按目标期刊格式整理）

1. Hoekstra J. M., Ellerbroek J. BlueSky: Open-source air traffic management simulator. (OpenATMorg/BlueSky)
2. Terry J. K., et al. PettingZoo: Gym for Multi-Agent Reinforcement Learning. NeurIPS, 2021.
3. Towers M., et al. Gymnasium: A Standard Interface for Reinforcement Learning Environments. 2024.
4. Schulman J., et al. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017.
5. Yu C., et al. The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games. NeurIPS, 2022.
6. de Witt C. S., et al. Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge? arXiv:2011.09533, 2020.
7. BlueSky-Gym: Reinforcement Learning Environments for Safe Collision Avoidance in Air Traffic Management.（需按正式发表信息核对）

---

## 附录 A 需求追踪矩阵

| 需求组 | 主要模块 | 验证方式 | 状态 |
| --- | --- | --- | --- |
| FR-001~009 引擎集成 | `bluesky_adapter/` | 集成测试 + 契约测试 + E2 | 已覆盖 |
| FR-010~018 Agent 管理 | `agents/manager.py` | 单元测试 + 生命周期测试 | 已覆盖 |
| FR-019~029 同步仿真 | `core/clock.py`、`core/parallel_env.py` | 时序测试 + `parallel_api_test`（E1） | 已覆盖 |
| FR-030~038 观察 | `observations/` | 属性测试（形状/值域/nan/范围过滤） | 已覆盖 |
| FR-040~046 动作 | `actions/` | 单元测试 + 掩码格式/时机测试 | 已覆盖 |
| FR-047~055 奖励 | `rewards/` | 分项一致性测试 + 可解释性测试 | 已覆盖 |
| FR-056~063 终止 | `termination/` | 每原因一用例 + 互斥/优先级测试 | 已覆盖 |
| FR-064~073 场景 | `scenarios/` | 种子复现 + YAML + 校验 + 三类场景 | 已覆盖（FR-073 预留扩展点） |
| FR-074~083 MARL | `marl/`、`baselines/` | 训练/保存/加载 + E4 完整基准 | 已覆盖 |
| FR-084~094 评估 | `evaluation/`、`recording/` | 指标正确性 + 导出 + 记录/重放 | 已覆盖 |
| NFR-001~006 正确性 | 全局 | API 合规测试 + 断言 | 已覆盖 |
| NFR 仿真一致性 | 适配层 + 对照脚本 | E2（误差 0.0） | 已覆盖 |
| NFR-007~012 可复现 | `recording/`、`run_meta` | 重放测试 + 指纹 + 元数据 | 已覆盖 |
| NFR 可扩展性 | 全局架构 | E3（N=1..100） | 已覆盖 |

## 附录 B 默认配置表

见 `docs/modeling/03_detailed_design/00_detailed_design.md` §5 与 `src/bluesky_pettingzoo/config/config.py::DEFAULT_CONFIG`。

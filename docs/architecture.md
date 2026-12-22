# 架构说明

## 1. 三层解耦

```
研究层  scenarios / baselines / marl / evaluation / recording / experiments
   │
环境核心  BlueSkyParallelEnv（门面编排）
   ├─ AgentManager（生命周期、ID 池、映射）
   ├─ SimClock（多速率时钟）
   ├─ EventBus（事件分发）
   ├─ ObservationBuilder（KnnObservationBuilder）
   ├─ ActionTranslator（DeltaActionTranslator + ActionMaskBuilder）
   ├─ RewardSystem（WeightedRewardSystem + 5 个 RewardTerm）
   └─ TerminationManager（RuleTerminationManager）
   │  抽象接口 EngineAdapter / ScenarioProvider / MetricsSink
适配层  bluesky_adapter（唯一 import bluesky 的包）
   ├─ BlueSkyAdapter（EngineLifecycle + CommandFactory + StateReader）
   ├─ FakeEngine（纯 numpy 运动学）
   ├─ RouteTracker（航点/进度/横向偏离）
   └─ UnitConverter（唯一单位换算点）
```

`core` 内部分为 `core.types`（纯数据结构与协议）与 `core.env`（门面与调度），避免插件包与门面包之间的包级依赖环。

## 2. 一次 `step()` 的时序

1. 校验动作字典：键集合 == `env.agents`，动作属于 `action_space`。
2. 按 `S_t` 计算掩码并翻译动作为目标值增量，裁剪并记录 `clipped`。
3. 同一仿真时刻统一下发指令。
4. 循环 `n_substeps = decision_interval / dt_sim` 次：检查进入时刻创建到期航班（登记 `AircraftEntered`）→ `engine.advance(dt_sim)` → 累积事件。
5. 经 `EventBus` 分发事件：`AgentManager` 更新生命周期（进入只登记、本步末尾激活；离场/完成/碰撞立即终止），`Recorder` 记录事件。
6. 取一次新快照 `S_next`。
7. `activated = newly_activated()`；返回键集合 = `acting ∪ activated`。
8. 构建观测（acting + activated）；奖励仅对 acting；终止判定仅对 acting（传入 `activated_at`）。
9. 按 `S_next` 计算下一步 `action_mask`；组装 `infos`。
10. 更新 `env.agents`（移除终止、加入新激活）；时钟前进并缓存 `S_next`；校验 `sim_time == step_count × decision_interval`。

## 3. 关键语义

### 3.1 生命周期

- `possible_agents` 固定不变；`agents` 动态增减。
- `entry_time <= 0` 的航班在 `reset` 时立即激活；其余航班在进入后的第一个决策边界末尾激活。
- 新激活 Agent 在本步返回值中带初始观测、零奖励、未终止；下一步开始提交动作。
- 终止与截断互斥，终止优先；原因写入 `infos[agent]["termination_reason"]`。

### 3.2 观测与动作

- 观测为固定维度 Dict；候选邻机排除自身、非活动飞机与感知范围外飞机；无效候选不参与风险排序。
- 动作语义为增量调整目标值；`action_mask` 为按维度 `int8` 三元组，`step` 返回的掩码基于 `S_next`。

### 3.3 奖励与安全

- 奖励分项之和恒等于 individual 奖励（`1e-6` 容差）；`r_final = (1-λ) r_ind + λ mean(r_ind)`。
- 碰撞惩罚只在 `SafetyTerm` 计一次；`TerminalTerm` 仅给到达奖励。
- `SafetyMonitor` 独立于奖励，按配置阈值统计 LoS/碰撞与最小间隔。

### 3.4 场景与可复现

- `seed` 写入 `ScenarioSpec`；指纹覆盖规格与生成航班。
- 场景校验保证首个航班 `entry_time = 0`、全部进入早于 `max_episode_time`、且结束前不存在无活动 Agent 的空窗。

## 4. 包依赖约束

- `bluesky_adapter` 是唯一允许 `import bluesky` 的包；`core` 及上层不得出现该导入（CI 边界守卫）。
- `UnitConverter` 是唯一单位换算点；配置与对外接口统一 SI。
- 组件通过 `ComponentRegistry` 按配置装配；`EventBus` 仅分发给 `AgentManager` 与 `Recorder`，`TerminationManager` 通过 `judge` 参数接收事件。

## 5. 阶段二实验流水线

阶段二在原三层解耦之上增加一条“配置 → 编排 → 守护 → 评估 → 校验 → 报表”的实验控制面。它不改变引擎适配边界，也不让 `bluesky_adapter` 之外的包导入 BlueSky。

```text
YAML 协议 ──> ExperimentProtocol ──> run_protocol / runner
                                      │  分片、子进程隔离、checkpoint、续训
                                      │  RunGuard（步数/墙钟/RSS/日志轮转）
                                      ▼
                              runs/<run_key>/ 6 文件 + guard/resource
                                      │
                                      ▼
                              eval.json + run_meta.json
                                      │
                    check_results ─> stats ─> tables ─> figures ─> paper
```

- **D11 / D15**：正式协议要求 `engine: bluesky`；协议哈希写入 run_meta，结果文件与 v0.1.0 FakeEngine 结果分离。
- **D12 / D14**：并行以 run 级子进程为主；`--shard i/n` 仅切分 run 集合，单个 run 内部仍保持顺序语义；轨迹级采样作为可选路径，不改变正式实验主路径。
- **D13 / D22**：`--device` 只影响神经网络更新与评估前向；环境采样和评估固定 CPU；评估前从最终 checkpoint 重载策略与状态归一化统计量。
- **D16**：统计表只从 `results/tables` 进入论文；当前结果无逐评估种子值，`pairing_unit=run`，该限制必须在论文中声明。
- **D17 / D18**：MAPPO 保留 `mappo` 与 `mappo_norm` 双路径；密度泛化改变 `state_dim = 1 + 13N`，主表只报 IPPO/Rule/Random，MAPPO 单列标注 `state_dim_mismatch`。

新增模块：`config/protocol.py`、`experiment/runner.py`、`experiment/run_store.py`、`experiment/guard.py`、`marl/trajectory_sampler.py`、`experiments/stats.py`、`experiments/report.py`、`experiments/check_results.py`。各模块与建模图 34~45 的对应关系见 `docs/modeling/03_detailed_design/00_detailed_design.md` §9.1。

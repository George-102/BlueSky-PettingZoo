# BlueSky-PettingZoo 实施计划（Master Plan）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 从零构建一个以 BlueSky 为底层引擎、符合 PettingZoo Parallel API 的飞机中心化多智能体空中交通仿真平台，并产出一篇可投 Elsevier CAS 系期刊的仿真平台论文。

**Architecture:** 三层解耦。
(1) **BlueSky 适配层**——全项目唯一 `import bluesky` 的地方，负责状态读取、指令下发、时间推进、单位换算、实例清理；
(2) **多智能体环境核心**——AgentManager（生命周期与 ID 池）、同步决策时钟、观测/动作/奖励/终止四个可插拔组件，只依赖适配层的抽象接口，因此可注入"假引擎"做纯单元测试；
(3) **研究层**——场景套件、基线智能体、IPPO/MAPPO、评估与记录、实验脚本。

**Tech Stack:** Python 3.11+、uv（依赖锁定并提交 lock）、bluesky-simulator（pin 版本）、pettingzoo 1.26.x、gymnasium、numpy、PyTorch（IPPO/MAPPO）、pytest + ruff + mypy、GitHub Actions、matplotlib（离线出图，不做交互渲染）。

**范围说明：** 本文件是**总体计划**（定位、需求评审、架构决策、里程碑、实验与论文路线）。每个里程碑开工前，另写一份 `docs/plans/<日期>-M<k>-<名称>.md` 的细粒度 TDD 任务清单（含逐条测试代码与命令）。M0 的详细任务分解已附在本文末尾作为范例。

---

## 1. 现状与机会分析

### 1.1 手上有什么

| 资产 | 状态 | 说明 |
| --- | --- | --- |
| [Communication.md](../../Communication.md) | 791 行，V1.0 | 需求说明书，FR-001~FR-094 + NFR-001~NFR-012 + E1~E5 实验 + 交付物 D1~D6 + 验收标准。结构完整、优先级清晰 |
| 代码 | 无 | 当前工作区为空，从零开始 |
| 算力 | 本机 GPU | 决定训练规模为"中等"：可跑 3 场景 × 3 方法 × 5 种子，飞机数上限建议 20~50 |
| 截止压力 | 无 | 按质量优先设计，里程碑按依赖排序而非时间 |

### 1.2 外部格局（写论文时的 Related Work 骨架）

| 方向 | 代表工作 | 缺口 |
| --- | --- | --- |
| 单智能体 RL 环境 | **BlueSky-Gym**（TU Delft, SIDs 2024），基于 BlueSky + Gymnasium，含 7 个基线环境 | 论文自陈局限：**只支持单智能体**，场景复杂度有限 |
| MARL 分离保障 | 2019 "Autonomous Air Traffic Controller"、2026 arXiv《Transformer-based MARL for Separation Assurance》等 | **各自在 BlueSky 上手搓环境**，观测/动作/奖励/场景互不一致，结果不可比、代码多不公开 |
| 多智能体接口标准 | **PettingZoo**（NeurIPS 2021），Parallel API + `parallel_api_test` | 尚无 BlueSky 的官方/通用 PettingZoo 环境 |
| 仿真期刊偏好 | Elsevier CAS 系（如 *Simulation Modelling Practice and Theory*） | 看重：明确需求、架构设计、**验证证据**、可复现性、案例研究 |

**结论：** 你的平台填补的是"BlueSky 有单智能体环境、但没有标准化多智能体环境"这个具体空白，且需求文档第 1 节列的 7 个痛点几乎逐条对应这个缺口。**这不是算法论文，是仿真平台论文**——写作重心在设计、验证、基准可用性。

### 1.3 论文贡献声明（建议的 4 条）

- **C1** 首个基于 BlueSky 的、符合 PettingZoo Parallel API 的**飞机中心化**多智能体仿真环境，填补 BlueSky-Gym 仅支持单智能体的空白。
- **C2** 面向动态交通的 **Agent 生命周期语义 + 多速率同步决策语义**的形式化定义与实现（含与"固定智能体集合"训练框架兼容的槽位模式）。
- **C3** **保真度验证**：平台运行结果与原生 BlueSky 在相同指令下轨迹一致（给出量化误差界），并提供确定性重放与配置哈希等可复现机制。
- **C4** **基准套件 + 基线结果**：3 类场景 × 4 类方法（Random / Rule-based / IPPO / MAPPO）+ 系统性配置消融（邻居数 K、决策间隔、奖励共享、交通密度），给出可复现的参考结果。

> 注意：**不要**在贡献里承诺"我们提出了更好的避碰算法"。第一篇论文的价值在平台，算法只是平台的可用性证明。

---

## 2. 需求评审意见（对 Communication.md）

### 2.1 值得保留的部分

- 飞机中心化 + 分布式决策 + Parallel API 三条建模原则清晰，是全文骨架。
- 明确区分 Simulation Timestep 与 Decision Interval（4.3 节）——这是多智能体 ATM 环境最容易做错的地方，必须保留并做成可验证的硬约束。
- 强调"安全性评价必须独立于奖励函数"（4.10 节）——这一点很多同类工作做不到，是加分项。
- E2 保真度对照实验——这是平台论文最硬的证据，必须做。

### 2.2 过重 / 需要裁剪的部分

| 需求 | 问题 | 建议 |
| --- | --- | --- |
| FR-009（多版本 BlueSky 适配） | 与 FR-007（实例隔离）叠加后风险极高：BlueSky 内部为模块级全局单例，版本差异会直接穿透适配层 | **降级为 P1 并缩小为"单一锁定版本 + 契约测试"**。论文 Limitations 明确写"仅验证 bluesky-simulator x.y.z" |
| FR-007（实例隔离） | 全局单例导致同进程多实例极可能互相污染 | 架构上改为"**单进程单实例**"，并行靠 multiprocessing 的进程级隔离；M0 探针必须实测 |
| FR-039（气象、禁飞区） | P2，但会显著扩大观测/场景复杂度 | 保持 Out of Scope，只在架构上预留 `ObservationBuilder` 的可插拔扩展点 |
| FR-094（结果可视化） | 交互式渲染成本高、对论文贡献边际小 | 改为 **matplotlib 离线图**（轨迹图、间隔曲线、学习曲线），不做 GUI |
| FR-018 / FR-029 / FR-045（细粒度生命周期与动作日志） | 记录项过多会拖慢 step | 做成**可开关的 Recorder**，默认关闭，论文实验开启；并单独量化其开销 |
| FR-083（未来接入更多 MARL 算法） | YAGNI | 只保证"环境不绑定任何算法"（接口解耦），不预先实现 |
| P0 数量 | 表面 P0 约 60 条，仍偏多 | 见 2.4 的重新分级：以"能否支撑 C1~C4"为唯一判据 |

### 2.3 需求文档中缺失、建议补充的内容

这些是把"能跑的代码"变成"可发表的平台"的关键，Communication.md 未覆盖：

1. **确定性重放（Deterministic Replay）**：记录 `seed + 场景参数 + 每步动作序列` → 可精确重建任意 episode。既是保真度实验的基础，也是审稿人复现的抓手。
2. **配置哈希与实验指纹**：每次运行把完整配置、依赖版本、git commit 写入结果元数据；论文表格的每一行都能追溯到一次运行。
3. **安全间隔判定的显式规则**：水平 5 NM / 垂直 1000 ft（可配），Loss of Separation 与 Collision 严格区分，判定代码独立于奖励。
4. **动作掩码（Action Mask）**：速度/高度已达性能边界时屏蔽无效动作，PettingZoo 原生支持 `infos[agent]["action_mask"]`。
5. **训练框架兼容性策略**：见 D3——严格模式 vs 槽位模式双封装。
6. **许可证合规**：BlueSky 是 **GPL-3.0**。若平台代码直接 `import bluesky`，分发时很可能被要求以 GPL-3.0 授权。**必须在写第一行代码前与导师确认授权策略**（建议直接采用 GPL-3.0，或保持适配层与核心的分离并做合规审查）。
7. **归档与引用**：Zenodo DOI + `CITATION.bib`，让论文的"可复现性"有可引用的实体。
8. **CI**：GitHub Actions 跑 lint + 单元测试 + `parallel_api_test`，保证长期不腐。
9. **性能回归基线**：M1 就测一次吞吐，后续每个里程碑对比，防止后期实验跑不动。
10. **API 稳定性承诺**：版本号语义化，公共接口变更走 deprecation，论文里才能说"可作为研究基础设施"。

### 2.4 建议的优先级重排

| 层级 | 内容 | 判据 |
| --- | --- | --- |
| **P0（论文必需）** | 适配层、AgentManager、同步时钟、Parallel API、观测/动作/奖励/终止、3 类场景、Random + Rule-based + IPPO + MAPPO、评估指标、记录导出、`parallel_api_test` 通过、保真度对照脚本、复现元数据 | 缺任一项则 C1~C4 有一条立不住 |
| **P1（显著加分）** | 确定性重放、槽位模式包装器、动作掩码、离线可视化、CI、完整文档、性能分解剖析 | 提升"基础设施"可信度 |
| **P2（留接口）** | 连续动作空间、气象/禁飞区、多扇区、更多 MARL 算法、交互渲染 | 写进 Future Work |

---

## 3. 关键设计决策（先冻结，再写代码）

每个决策给出推荐方案与理由；**M0 探针若推翻某条，按实测结果修订并记录在 `docs/decisions.md`**。

### D1｜BlueSky 集成方式 → 进程内单实例 + 进程级并行

- 推荐：`BlueSkyAdapter` 在进程内直接驱动 BlueSky，**一个进程只允许一个活动仿真实例**；训练时用 `multiprocessing` 的 SyncVectorEnv，每个 worker 进程一个实例。
- 理由：BlueSky 的 `traf` / `sim` / `stack` 等是模块级单例，同进程多实例共享状态，FR-007 在进程内几乎无法保证；进程级隔离既满足隔离要求，又不引入 IPC 序列化开销。
- 备选（仅当探针证明单实例也不可靠）：每个环境实例一个子进程 + 共享内存传状态。代价是 step 延迟上升、实现复杂。
- **M0 必测**：(a) 连续 `reset()` 100 次，初始状态逐位一致；(b) 两个实例交替 step 是否互相污染；(c) 关闭并重建实例后是否有残留。

### D2｜时间语义 → 多速率同步，指令在决策边界统一生效

- `dt_sim`（BlueSky 物理步长，如 0.1 s）与 `decision_interval`（如 5 s）必须满足 `decision_interval / dt_sim ∈ ℤ`，否则 `reset()` 直接报错。
- `env.step(actions)` 内部：校验动作 → 下发指令 → 循环推进 `dt_sim` 共 N 步 → 期间处理进出港事件 → 到边界统一生成观测/奖励/终止。
- 两个决策点之间：飞机按已下发指令与自动驾驶飞行，**不重复索要动作**。
- 决策间隔中途进入的飞机：按场景默认航路飞行，**下一个决策边界**才激活其 Agent。
- 硬约束：`env.sim_time` 必须等于 `step_count * decision_interval`（写成断言，测试覆盖）。

### D3｜动态 Agent 与 `possible_agents` → ID 池 + 双模式封装

- `possible_agents`：场景定义阶段固定的 ID 池（如 `AC000`…`AC{N-1}`），**在 `reset()` 前后都不变**（PettingZoo 硬要求）。
- `agents`：当前活动 Agent，episode 内可增可减（PettingZoo 明确允许 "agents can be added or removed"）。
- 风险：部分训练框架假设智能体集合固定，中途加入会崩。
- 方案：提供两个入口
  - `BlueSkyParallelEnv`：**严格 PettingZoo 语义**，`agents` 动态变化；
  - `SlotModeWrapper`：把 `possible_agents` 全量作为 `agents`，未激活/已终止的槽位返回全零观测 + `action_mask` 全 0 + reward 0，动作被忽略。保证与"固定智能体集合"框架兼容。
- **M2 必测**：`pettingzoo.test.parallel_api_test` 在两种模式下都通过；若官方测试对"中途加入 Agent"有限制，则以槽位模式为默认、严格模式为可选，并在论文中如实说明。

### D4｜观测空间 → 固定维度 Dict + K 近邻 + Mask

```
observation = {
  "own":            Box(low, high, shape=(F_own,)),      # 自身状态 + 飞行意图
  "neighbors":      Box(low, high, shape=(K, F_nb)),    # K 架最近/最危险邻机
  "neighbor_mask":  MultiBinary(K),                      # 填充位标记
}
```

- `own`：归一化位置（相对空域中心或自身航路）、高度、速度、航向（sin/cos 编码避免 0/360 断裂）、垂直速度、到下一航点的距离与方位、当前目标航向/速度/高度偏差、任务进度。
- `neighbors` 每行：相对位置（Δx, Δy, Δalt）、相对速度、相对航向、**CPA、TCPA**、是否在冲突窗口内的指示位。
- **排序准则**：默认按 CPA/TCPA 风险排序而非纯距离（更贴合避碰任务），可配置。
- **CPA/TCPA 无解或 TCPA<0 时**必须 clip 到边界并置指示位，禁止出现 inf/nan（写单元测试）。
- 统一单位：位置用 km（或 NM，二选一并全项目一致）、速度 m/s、高度 m，**在配置与文档中声明**；BlueSky 内部 SI，航空惯用单位（ft/kts/ft·min⁻¹）的换算只出现在适配层 `units.py`。
- 归一化规则全部写进配置文件，论文中给出公式表。
- `env.state()`：全槽位拼接的全局状态，供 MAPPO 的集中式 Critic 使用；**不进入 `observation`**。

### D5｜动作空间 → `MultiDiscrete` 增量式控制

- `MultiDiscrete([5, 3, 3])`：航向（大幅左/小幅左/保持/小幅右/大幅右）、速度（减/保持/加）、垂直（降/保持/升）。
- **语义为"调整目标值"（增量），不是绝对值**：动作 → 目标航向/目标速度/目标垂直速度的增量 → 转换为 BlueSky 指令（如 HDG/SPD/VS，具体指令名与参数由 M0 探针确认）。
- 理由：动作空间小、与自动驾驶天然兼容、跨机型通用、训练更稳。
- 非法/越界动作：clip 到性能边界，并在 `infos[agent]["action_clipped"]` 记录；原始动作与实际执行动作都进 Recorder。
- 动作掩码：速度或高度到达性能边界时屏蔽对应维度，通过 `infos[agent]["action_mask"]` 提供。
- 连续动作空间留 P1（配置开关 + 同一 ActionTranslator 接口）。

### D6｜奖励 → 可解释分项 + 可配权重 + 混合共享

```
r_i = w_safety * r_safety + w_eff * r_eff + w_prog * r_progress
    + w_man * r_maneuver + w_term * r_terminal
r_i_final = (1 - λ) * r_i + λ * mean_j(r_j)      # λ ∈ [0,1] 可配
```

- `r_safety`：基于实际间隔与 CPA/TCPA 的连续惩罚（hinge/sigmoid），冲突与碰撞另有大额惩罚。
- `r_progress`：**建议做成 potential-based shaping**（到目标距离的势函数差分），这样在理论上不改变最优策略——论文里可以把这作为设计论点写。
- `r_eff`：相对计划航迹的延误/路径增量惩罚。
- `r_man`：动作变化惩罚（控制平滑性）。
- 每一步把各分项写入 `infos[agent]["reward_terms"]`（dict[str, float]），满足"可解释"要求。
- **安全评价独立**：碰撞/LoS 由 `evaluation` 模块按规则独立统计，**不依赖奖励**。

### D7｜终止与截断

| 事件 | termination | truncation |
| --- | --- | --- |
| 到达目标航点/完成计划 | ✅ | ❌ |
| 碰撞 | ✅ | ❌ |
| 离开任务空域（场景定义为失败/正常离开） | ✅ | ❌ |
| 失去间隔持续超过容忍时间 | ✅（可配） | ❌ |
| Episode 超过最大仿真时间 | ❌ | ✅ |
| Agent 超过个体任务时限 | ❌ | ✅ |

- `infos[agent]["termination_reason"]` 给出枚举字符串。
- Episode 结束：所有 Agent 终止，或全局超时。

### D8｜场景与随机性

- 场景 = **YAML 配置 + 生成器**（`numpy.random.Generator`，显式 seed）。
- 三类基准场景：
  - **S1 Crossing**：2~6 架，航路在中心区域交叉；考察基本避碰与协同。
  - **S2 Merging**：4~8 架，从不同方向汇入同一航路；考察间隔保持与流量效率。
  - **S3 Dense**：10~50 架，有限空域内动态进出；考察动态生命周期与可扩展性。
- 每个场景支持：飞机数、交通密度、进入时间、初始状态抖动（domain randomization）、难度分级。
- 评估用**固定种子集**（如 20 个），训练用随机种子；两者分离并写进配置。
- 场景可保存/加载为标准配置文件；`seed + 配置` 唯一决定初始场景。

### D9｜训练框架 → 自研轻量 IPPO / MAPPO

- 推荐：自写 PyTorch 实现（参数共享 + `env.state()` 做 CTDE），依赖只有 torch/numpy。
- 理由：完全可控、逐行可复现、论文里能精确描述；避免 RLlib/MARLlib 的重依赖与版本漂移。
- 组件：RolloutBuffer（处理变长 agent 集合与 mask）、共享 Actor、MAPPO 的集中式 Critic、GAE、PPO 更新、评估循环、checkpoint。
- 训练规模（GPU 可承受）：每 run 预算以 **env steps** 计（建议先定 1~2M steps，**M1 实测吞吐后再定稿**）；3 场景 × 3 方法 × 5 种子。
- 课程学习（从 2 架逐步加到 N 架）作为不收敛时的第一手段。

### D10｜记录、评估与导出

- 记录：**JSONL（episode 级事件/指标）+ NPZ（轨迹数组）**，Recorder 默认关闭。
- 指标计算与训练解耦，独立 `evaluation` 模块。
- 元数据：配置快照、依赖版本、git commit、seed、平台版本 → 每次运行一个 `run_meta.json`。
- 导出 CSV/JSON；论文所有表格与图**必须由脚本从原始结果生成**，禁止手填数字。

---

## 4. 系统架构

### 4.1 分层与数据流

```
┌─────────────────────────────────────────────────────────────┐
│ 研究层  scenarios / baselines / marl / evaluation / recording│
│         experiments(E1..E5) → results → figures              │
└───────────────┬─────────────────────────────┬───────────────┘
                │ env.reset()/step()           │ 指标/记录
┌───────────────▼─────────────────────────────▼───────────────┐
│ 环境核心  BlueSkyParallelEnv (pettingzoo.ParallelEnv)        │
│  ├─ AgentManager   ID 池、激活/终止、aircraft↔agent 映射      │
│  ├─ SimClock       dt_sim / decision_interval / step 计数    │
│  ├─ ObservationBuilder   own + K 近邻 + mask（向量化）        │
│  ├─ ActionTranslator      动作 → 目标值增量 → 指令（可掩码）   │
│  ├─ RewardSystem          分项 + 混合共享                     │
│  └─ TerminationManager    termination / truncation + 原因     │
└───────────────┬─────────────────────────────────────────────┘
                │ 抽象接口 EngineAdapter（Protocol）
┌───────────────▼─────────────────────────────────────────────┐
│ 适配层  bluesky_adapter（唯一 import bluesky 的包）           │
│  ├─ engine.py     初始化/重置/推进/状态读取/实例清理          │
│  ├─ commands.py   指令下发与合法性校验                        │
│  ├─ state.py      批量状态快照 → numpy 数组                  │
│  └─ units.py      SI ↔ 航空单位换算（唯一换算点）             │
└─────────────────────────────────────────────────────────────┘
        ↑ 可替换为 FakeEngine（纯 numpy 运动学）用于单元测试
```

**一步 `step()` 的时序（必须严格按此顺序，测试覆盖）：**

1. 校验动作字典：键集合 == `env.agents`，值在 action space 内；缺失/多余/越界一律抛错。
2. `ActionTranslator` → 目标值增量 → 掩码/clip → `EngineAdapter.apply_commands()`（**同一仿真时刻统一下发**）。
3. 循环 `n = decision_interval / dt_sim` 次：`EngineAdapter.advance(dt_sim)`；每次推进后检查新飞机进入、飞机离场、碰撞/LoS 事件（事件累积，不提前返回）。
4. `AgentManager` 依据事件更新生命周期：激活新 Agent（下一个边界才索要动作）、终止已离开/已完成的 Agent。
5. `ObservationBuilder` 统一生成**所有活动 Agent** 的观测（同一状态快照）。
6. `RewardSystem` 计算分项与混合奖励。
7. `TerminationManager` 判定 termination / truncation 与原因。
8. Recorder 记录；`env.agents` 更新；返回五元组。

### 4.2 目录结构

```
bluesky-pettingzoo/
├── pyproject.toml                 # 依赖、ruff/mypy/pytest 配置
├── uv.lock                        # 锁定依赖（提交）
├── README.md  LICENSE  CITATION.bib
├── docs/
│   ├── plans/                     # 本计划 + 各里程碑细粒度计划
│   ├── decisions.md               # D1~D10 决策与探针修订记录
│   ├── bluesky_api_notes.md       # M0 探针产出的 API 事实
│   ├── architecture.md  api.md  scenarios.md  reproducibility.md
├── src/bluesky_pettingzoo/
│   ├── config/                    # 默认配置 + schema 校验
│   ├── bluesky_adapter/           # engine.py commands.py state.py units.py
│   ├── agents/                    # manager.py（生命周期、ID 池、映射）
│   ├── core/                      # parallel_env.py clock.py events.py protocol.py
│   ├── observations/              # builder.py cpa.py normalizer.py
│   ├── actions/                   # translator.py masks.py
│   ├── rewards/                   # system.py terms.py
│   ├── termination/               # manager.py reasons.py
│   ├── scenarios/                 # base.py crossing.py merging.py dense.py generator.py
│   ├── wrappers/                  # slot_mode.py recorder.py stats.py
│   ├── baselines/                 # random_agent.py rule_based_agent.py
│   ├── marl/                      # networks.py buffer.py ppo.py ippo.py mappo.py train.py
│   ├── evaluation/                # metrics.py safety.py exporters.py
│   └── recording/                 # recorder.py replay.py
├── tests/
│   ├── unit/                      # 纯 numpy，无 bluesky 依赖
│   ├── integration/               # 真实 BlueSky
│   └── api/                       # parallel_api_test 两种模式
├── experiments/                   # e1_api.py e2_fidelity.py e3_perf.py e4_marl.py e5_ablation.py
└── scripts/                       # vanilla_bluesky_reference.py（E2 对照组）等
```

**边界原则：** `core/` 及其上层不得出现 `import bluesky`；`bluesky_adapter/` 不得出现 reward/observation 概念。CI 中用一条 grep 规则守住这条边界。

---

## 5. 里程碑与验收

> 每个里程碑：目标 / 交付物 / 验收证据 / 主要风险 / 可裁剪项。
> 顺序即依赖顺序；**每个里程碑结束打 tag**（`v0.1.0` … `v1.0.0`）。

### M0｜技术探针（Spike）

- **目标**：把 BlueSky 无界面 API 的事实摸清，验证 D1（单实例隔离）与 D2（时间推进可控）。
- **交付物**：`docs/bluesky_api_notes.md`（记录：如何初始化/重置、如何创建飞机、可用指令名与参数、状态数组字段与单位、如何推进 dt、如何读取事件、关闭/清理方式）；探针脚本 `scripts/spike_*.py`。
- **验收证据**：
  - 建 2 架飞机 → 下发航向/速度/垂直指令 → 推进 1000 步 → 状态可读且数值合理；
  - 连续 `reset()` 100 次，初始状态逐位一致；
  - 两个实例交替 step，状态互不污染（**若污染，D1 改为子进程方案并记录**）；
  - `decision_interval / dt_sim` 非整数时能被检测并报错。
- **风险**：BlueSky 无 GUI 模式的初始化路径与模块级单例行为（最高风险项）。
- **可裁剪**：无（不可裁剪，它是所有后续工作的前提）。

### M1｜适配层 + 单机跑通 + 保真度对照

- **目标**：`EngineAdapter` 抽象 + 真实实现 + `FakeEngine`，单机（单 Agent）闭环可用。
- **交付物**：`bluesky_adapter/`、`core/protocol.py`、`tests/unit`（FakeEngine 覆盖）、`scripts/vanilla_bluesky_reference.py`（**E2 对照组，必须现在写，后期补不上**）。
- **验收证据**：单元测试通过；真实引擎下"建飞机→下指令→推进→读状态"集成测试通过；首次吞吐基线记录到 `docs/perf_baseline.md`。
- **风险**：单位换算错（ft/kts 与 SI 混用）→ 契约测试里写死已知数值。
- **可裁剪**：多指令类型（先只支持航向/速度/垂直三类）。

### M2｜多智能体核心 + PettingZoo 合规

- **目标**：`BlueSkyParallelEnv` + `AgentManager` + `SimClock` + 槽位模式包装器。
- **交付物**：`core/parallel_env.py`、`agents/manager.py`、`wrappers/slot_mode.py`、`tests/api/`。
- **验收证据**：`pytest tests/api -q` 全绿（两种模式各跑一遍 `parallel_api_test`）；`env.agents` 动态增减行为符合 D3；`env.state()` 形状稳定；reset 后 `possible_agents` 与空间字典不变。
- **风险**：官方测试对"中途加入 Agent"的态度未知 → 以槽位模式兜底。
- **可裁剪**：槽位模式可推迟到 M5（若训练框架不敏感）。

### M3｜观测 / 动作 / 奖励 / 终止

- **目标**：四个可插拔组件 + 配置化 + 可解释奖励。
- **交付物**：`observations/`、`actions/`、`rewards/`、`termination/`、`config/`。
- **验收证据**：
  - 观测：形状/取值域/无 nan/inf 的属性测试（含 CPA/TCPA 退化情形）；mask 与真实邻机数一致；
  - 动作：越界与非法动作被 clip/屏蔽且记录；指令下发后飞机状态按预期变化；
  - 奖励：`reward_terms` 分项之和 == 返回奖励（浮点容差）；λ=0/1 时退化为纯 individual/shared；
  - 终止：每种 termination/truncation 原因都有对应测试用例。
- **风险**：CPA/TCPA 数值退化；奖励尺度失衡导致不收敛（留到 M5 调）。
- **可裁剪**：连续动作空间（P1）。

### M4｜场景套件 + 记录与评估

- **目标**：3 类场景 + 生成器 + Recorder + 指标体系。
- **交付物**：`scenarios/`、`recording/`、`evaluation/`、`wrappers/recorder.py`。
- **验收证据**：
  - 同 seed 两次生成场景逐位一致；不同 seed 有差异；
  - 3 场景各能独立加载运行并产出指标；
  - 指标独立于奖励：人为构造冲突场景，LoS/碰撞计数正确；
  - 导出 CSV/JSON 可被 pandas 直接读取。
- **风险**：S3 Dense 的动态进出与 D3 生命周期交互复杂。
- **可裁剪**：确定性重放（P1，但强烈建议做——E2 与复现都靠它）。

### M5｜基线智能体 + IPPO / MAPPO

- **目标**：Random / Rule-based / IPPO / MAPPO 可训练可评估。
- **交付物**：`baselines/`、`marl/`、训练与评估入口、checkpoint。
- **验收证据**：
  - Rule-based 在 S1 上零碰撞完成（作为"合理基线"，不能是稻草人）；
  - IPPO/MAPPO 在 S1 小规模（2~4 架）上回报明显优于 Random 并能收敛；
  - checkpoint 保存/加载后评估结果一致；
  - 训练日志含 `run_meta.json`（配置/版本/commit/seed）。
- **风险**：不收敛、样本效率差 → 课程学习、缩短 episode、调整奖励权重、必要时降低任务难度。
- **可裁剪**：MAPPO 的集中式 Critic（若实现成本高，可先 IPPO + 说明）。

### M6｜论文实验 E1~E5

- **目标**：产出全部实验数据与图表。
- **交付物**：`experiments/`、`results/`、`figures/`、`docs/experiment_log.md`。
- **验收证据**：每个实验脚本可一键重跑；所有图表由结果文件生成；数据与图表一一对应。
- **风险**：实验量过大 → 按 E1/E2/E3（平台证据，必做）→ E4（基准，必做）→ E5（消融，可减项）的顺序推进。
- **可裁剪**：E5 的维度数量（保留决策间隔与奖励共享两项即可）。

### M7｜论文 + 开源发布

- **目标**：完成中英双版论文、README、文档、Zenodo 归档。
- **交付物**：`paper/`、`docs/`、GitHub Release、`CITATION.bib`、Zenodo DOI。
- **验收证据**：论文编译无警告；所有图表在正文被引用；所有数字与结果文件一致；新人按 README 能跑通 Quick Start。
- **风险**：审稿人质疑新颖性或复现性 → 用 C1~C4 + 复现清单 + 归档回应。

---

## 6. 实验矩阵（期刊版）

| 编号 | 目的 | 方法 | 关键指标 | 产出图表 |
| --- | --- | --- | --- | --- |
| **E1** API 合规 | 证明接口规范 | 官方 `parallel_api_test`（严格模式 + 槽位模式）；与 AEC 包装器互转；RL 框架冒烟测试 | 通过/失败项、测试用例数 | 表：合规项清单 |
| **E2** 保真度 | 证明没改变 BlueSky 行为 | 对照组=原生 BlueSky 脚本；实验组=平台 + 动作重放策略；相同初始条件与指令 | 位置/高度/速度/航向的最大与平均绝对误差 | 图：轨迹叠加；图：误差随时间；表：误差统计（3 场景 × 3 决策间隔） |
| **E3** 性能与扩展性 | 证明可用规模 | N ∈ {1,5,10,20,50,100}（上限视实测）；多进程并行下的吞吐 | env steps/s、sim steps/s、step 延迟 p50/p95、内存、CPU、耗时分解 | 图：吞吐-N 曲线；图：延迟箱线；图：耗时分解堆叠柱 |
| **E4** MARL 基准 | 证明平台能支撑研究 | 4 方法（Random / Rule-based / IPPO / MAPPO）× 3 场景 × 5 训练种子；评估用固定 20 个种子 | 碰撞数、LoS 次数与率、最小间隔、任务完成率、平均飞行时间、路径效率、延误、机动次数、episode return、收敛速度、种子间方差 | 图：学习曲线（均值±带）；图：安全-效率散点；表：主结果表 |
| **E5** 消融 | 给出建模建议 | 以最强方法为主，维度：K ∈ {1,3,5,10}；决策间隔 ∈ {1,5,10}s；奖励 individual/shared/混合；交通密度低/中/高 | 安全性与效率指标随配置变化 | 表：消融结果；图：关键维度趋势 |

**训练预算**：以 env steps 计（建议起点 1~2M steps/run），**M1 实测吞吐后定稿**，写进 `docs/experiment_log.md`。评估统一用固定种子集，保证跨方法可比。

**统计规范**：多种子结果统一报 mean ± std（并给 min/max 或置信区间）；主结果表同时给出安全与效率两类指标，避免只报好看的。

---

## 7. 论文骨架（Elsevier CAS 系）

1. **Introduction** — 动机、现有缺口（逐条对应 Communication.md 第 1 节痛点）、贡献 C1~C4。
2. **Related Work** — 空中交通仿真器；RL 环境标准化（Gymnasium / PettingZoo）；BlueSky-Gym 及其单智能体局限；MARL 在分离保障中的进展与"环境不可比"问题。
3. **Requirements & Design Principles** — 从需求文档提炼 R1~R6（飞机中心化、分布式执行、同步决策、动态生命周期、保真、可复现）。
4. **Architecture** — 分层图、模块职责、数据流、`step()` 时序。
5. **Implementation** — Agent 生命周期语义、多速率时钟、观测/动作/奖励的公式与默认值、场景生成、可复现机制（seed / replay / 配置哈希）。
6. **Validation** — E1 接口合规、E2 保真度、E3 性能与扩展性。
7. **Benchmark Study** — E4 基线对比、E5 消融。
8. **Discussion** — 设计权衡（严格模式 vs 槽位模式、增量动作 vs 绝对动作、奖励共享）、局限、Threats to Validity。
9. **Conclusion & Future Work** — 扇区中心化、层级 MARL、复杂空域约束、连续动作。
- **Appendix** — 需求追踪矩阵、默认配置表、复现指南。

**写作纪律（务必遵守）：**
- 所有数字、组件数量、测试用例数、实验步数必须与代码和结果文件一致；**图表全部由脚本生成，禁止手填**。
- 每张图表必须在正文中被引用；参考文献严格按行文出现顺序编号，不留孤儿文献。
- 引用必须可检索；无法核实的文献一律替换。
- 避免"不是…而是…""需要说明的是"这类 AI 腔句式，保持学术直述。
- **XeLaTeX + cas-dc 模板**下 `T1 fontenc` 会把数学负号渲染成 `*`；所有负号用文本连字符或改字体配置，并在编译后逐表检查。

**候选投稿方向**（按契合度）：*Simulation Modelling Practice and Theory* → *Transportation Research Part C* → *Aerospace Science and Technology* / *Expert Systems with Applications*。投稿前核对目标期刊的 aims & scope 与模板要求。

---

## 8. 风险登记表

| # | 风险 | 概率 | 影响 | 缓解措施 | 触发信号 |
| --- | --- | --- | --- | --- | --- |
| R1 | BlueSky 全局单例导致实例隔离失败 | 高 | 高 | M0 探针；单进程单实例；multiprocessing 并行 | 两个实例交替 step 后状态串扰 |
| R2 | 无界面 API 不稳定 / 版本漂移 | 中高 | 高 | pin 版本；适配层单点隔离；契约测试 | 升级后契约测试失败 |
| R3 | 动态 Agent 与训练框架不兼容 | 中高 | 中 | 槽位模式包装器；双模式 | 训练框架在 agent 集合变化时报错 |
| R4 | MARL 不收敛 / 样本效率差 | 中 | 高 | 课程学习；potential-based shaping；缩短 episode；降难度 | 回报长期低于 Rule-based |
| R5 | 吞吐不足，实验做不完 | 中 | 中 | M1 建性能基线；观测构建向量化；必要时减 N 或种子数 | E3 吞吐远低于预算 |
| R6 | 许可证（BlueSky GPL-3.0） | 中 | 高 | 开工前确认授权策略；适配层与核心分离 | 法务/导师意见不明 |
| R7 | 新颖性被质疑（与 BlueSky-Gym 重叠） | 中 | 高 | 突出多智能体 + 生命周期 + 基准 + 保真验证；正面对比 | 审稿意见指向 BlueSky-Gym |
| R8 | 缺少"被他人使用"的证据 | 中 | 中 | 开源 + 文档 + Zenodo + 复现清单 | 审稿人质疑实用性 |
| R9 | 论文数字与代码/结果不一致 | 中 | 高 | 图表脚本化；结果文件唯一来源 | 复核时出现对不上 |
| R10 | 需求蔓延（P0 过多） | 高 | 中 | 2.4 的分级为准；新增需求一律进 P1/P2 | 里程碑验收被拖期 |

---

## 9. 工程规范

- **环境**：`uv` 管理，提交 `uv.lock`；Python 3.11+；BlueSky 版本 pin 死。
- **质量门**：ruff（lint+format）、mypy（核心模块严格模式）、pytest；核心模块覆盖率目标 ≥ 80%。
- **测试分层**：`tests/unit`（纯 numpy + FakeEngine，必须快）、`tests/integration`（真实 BlueSky）、`tests/api`（PettingZoo 合规）。
- **CI**：GitHub Actions 跑 lint + unit + api；integration 每日或手动触发。
- **提交**：Conventional Commits；每个里程碑打 tag；论文相关数据变更单独提交。
- **可复现**：每次实验产出 `run_meta.json`（配置快照、依赖版本、git commit、seed、平台版本）。
- **边界守卫**：CI 中用 grep 规则禁止 `core/` 及上层 `import bluesky`。
- **文档**：README（安装、Quick Start、复现）、`docs/api.md`、`docs/scenarios.md`、`docs/reproducibility.md`。
- **归档**：结果与代码发布 GitHub Release + Zenodo DOI，提供 `CITATION.bib`。

---

## 10. 需求追踪矩阵

| 需求组 | 主要模块 | 验证方式 | 论文位置 |
| --- | --- | --- | --- |
| FR-001~009 引擎集成 | `bluesky_adapter/` | 集成测试 + 契约测试 | §4、§6(E2) |
| FR-010~018 Agent 管理 | `agents/manager.py` | 单元测试 + 生命周期测试 | §5.1 |
| FR-019~029 同步仿真 | `core/clock.py`、`parallel_env.py` | 时序测试 + `parallel_api_test` | §5.2 |
| FR-030~038 观察 | `observations/` | 属性测试（形状/值域/nan） | §5.3 |
| FR-040~046 动作 | `actions/` | 单元测试 + 指令生效集成测试 | §5.4 |
| FR-047~055 奖励 | `rewards/` | 分项一致性测试 | §5.5 |
| FR-056~063 终止 | `termination/` | 每种原因一个用例 | §5.6 |
| FR-064~073 场景 | `scenarios/` | 种子复现测试 + 场景冒烟 | §5.7、§7 |
| FR-074~083 MARL | `marl/`、`baselines/` | 训练冒烟 + 评估一致性 | §7(E4) |
| FR-084~094 评估 | `evaluation/`、`recording/` | 指标正确性测试 | §6、§7 |
| NFR-001~006 正确性 | 全局 | API 测试 + 断言 | §6(E1) |
| NFR 仿真一致性 | 适配层 + 对照脚本 | E2 | §6(E2) |
| NFR-007~012 可复现 | `recording/`、元数据 | 重放测试 | §6、附录 |
| NFR 可扩展性 | 全局架构 | E3 | §6(E3) |

---

## 11. M0 详细任务分解（范例，可直接执行）

> 后续里程碑按同样粒度各写一份计划文件。

### Task 0.1：仓库与环境初始化

**Files:**
- Create: `pyproject.toml`、`uv.lock`、`.gitignore`、`README.md`、`LICENSE`
- Create: `docs/bluesky_api_notes.md`、`docs/decisions.md`

- [ ] **Step 1: 初始化 git 仓库与目录骨架**

```bash
git init
mkdir -p src/bluesky_pettingzoo/{config,bluesky_adapter,agents,core,observations,actions,rewards,termination,scenarios,wrappers,baselines,marl,evaluation,recording}
mkdir -p tests/{unit,integration,api} experiments scripts docs/plans
```

- [ ] **Step 2: 写 `pyproject.toml`（依赖 pin 死 BlueSky 版本）**

```toml
[project]
name = "bluesky-pettingzoo"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "bluesky-simulator==1.1.1",   # M0 探针确认可用版本后锁定
    "pettingzoo>=1.26,<1.27",
    "gymnasium>=1.0",
    "numpy>=1.26",
    "pyyaml>=6.0",
]

[project.optional-dependencies]
train = ["torch>=2.2"]
dev = ["pytest>=8", "pytest-cov", "ruff", "mypy"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
markers = ["integration: 需要真实 BlueSky 引擎"]
```

- [ ] **Step 3: 建环境并安装**

```bash
uv sync --extra dev
uv run python -c "import bluesky, pettingzoo, gymnasium; print('ok')"
```
Expected: 输出 `ok`，无 ImportError。

- [ ] **Step 4: 提交**

```bash
git add -A && git commit -m "chore: 初始化项目骨架与依赖锁定"
```

### Task 0.2：探明 BlueSky 无界面 API

**Files:**
- Create: `scripts/spike_headless.py`
- Create/Modify: `docs/bluesky_api_notes.md`

- [ ] **Step 1: 写探针脚本**，覆盖以下动作各一次并打印结果：
  - 初始化仿真（无 GUI）；
  - 创建 2 架飞机（位置/高度/速度/航向）；
  - 下发航向、速度、垂直三类指令；
  - 推进若干 `dt` 并读回全部飞机状态；
  - 触发一次重置/清理。
- [ ] **Step 2: 运行并记录事实**到 `docs/bluesky_api_notes.md`，必须回答：
  - 初始化与重置的准确调用方式；
  - 可用指令名、参数格式与单位；
  - 状态数组的字段名、形状与单位（SI 还是航空单位）；
  - 推进时间的准确入口与步长默认值；
  - 事件（生成/离场/冲突）的获取方式；
  - 是否存在模块级全局单例，清理/重建的正确顺序。
- [ ] **Step 3: 提交**

```bash
git add scripts/spike_headless.py docs/bluesky_api_notes.md
git commit -m "docs: 记录 BlueSky 无界面 API 事实"
```

### Task 0.3：验证 D1（单实例隔离）与 D2（时间可控）

**Files:**
- Create: `scripts/spike_isolation.py`
- Create: `tests/integration/test_spike_contract.py`
- Modify: `docs/decisions.md`

- [ ] **Step 1: 写失败测试**（先写测试，再验证假设）

```python
import pytest

pytestmark = pytest.mark.integration


def test_reset_is_deterministic(spike_engine):
    """连续 reset 100 次，初始状态必须逐位一致。"""
    states = []
    for _ in range(100):
        spike_engine.reset(seed=42)
        states.append(spike_engine.snapshot())
    for s in states[1:]:
        assert (s == states[0]).all()


def test_two_instances_do_not_interfere(make_engine):
    """两个实例交替 step，状态不得互相污染。"""
    a, b = make_engine(seed=1), make_engine(seed=2)
    a.reset(seed=1)
    b.reset(seed=2)
    for _ in range(50):
        a.advance(0.1)
        b.advance(0.1)
    a2, b2 = make_engine(seed=1), make_engine(seed=2)
    a2.reset(seed=1)
    b2.reset(seed=2)
    for _ in range(50):
        a2.advance(0.1)
    assert (a.snapshot() == a2.snapshot()).all()
    assert (b.snapshot() == b2.snapshot()).all()


def test_non_integer_ratio_is_rejected(spike_engine):
    """decision_interval / dt_sim 非整数必须报错。"""
    with pytest.raises(ValueError):
        spike_engine.configure(dt_sim=0.1, decision_interval=0.15)
```

- [ ] **Step 2: 运行，确认按预期失败或暴露污染**

```bash
uv run pytest tests/integration/test_spike_contract.py -v
```

- [ ] **Step 3: 若污染不可消除**，在 `docs/decisions.md` 把 D1 修订为"子进程隔离"，并在本计划中同步修改 §3 D1 与 §4 架构图。
- [ ] **Step 4: 提交**

```bash
git add scripts/spike_isolation.py tests/integration/test_spike_contract.py docs/decisions.md
git commit -m "test: 验证 BlueSky 单实例隔离与时间步约束"
```

### Task 0.4：最小 PettingZoo 骨架（不接 BlueSky）

**Files:**
- Create: `src/bluesky_pettingzoo/core/parallel_env.py`
- Create: `tests/api/test_parallel_api.py`

- [ ] **Step 1: 写失败测试**

```python
from pettingzoo.test import parallel_api_test
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv


def test_parallel_api_compliance():
    env = BlueSkyParallelEnv(engine="fake", max_aircraft=4)
    parallel_api_test(env, num_cycles=200)
```

- [ ] **Step 2: 运行确认失败**（模块不存在）

```bash
uv run pytest tests/api/test_parallel_api.py -v
```
Expected: FAIL（`ModuleNotFoundError`）。

- [ ] **Step 3: 实现最小骨架**（FakeEngine 驱动，`possible_agents` 固定、`agents` 可增减、`reset/step` 返回五元组、`observation_space`/`action_space`/`state()` 齐全）。
- [ ] **Step 4: 运行确认通过**

```bash
uv run pytest tests/api/test_parallel_api.py -v
```
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add src/bluesky_pettingzoo/core/parallel_env.py tests/api/test_parallel_api.py
git commit -m "feat: 最小 PettingZoo Parallel 环境骨架（FakeEngine）"
```

---

## 12. 自查记录

- **需求覆盖**：Communication.md 的 FR-001~094、NFR-001~012、E1~E5、D1~D6 均在 §10 追踪矩阵中有对应模块与验证方式。
- **占位符扫描**：本文件不含 TBD/TODO；BlueSky 具体 API 名称标记为"M0 探针确认"，属于有明确产出物的探索任务而非占位符。
- **一致性**：§3 的 D1~D10 与 §4 架构、§5 里程碑、§6 实验矩阵中的命名一致（`EngineAdapter`、`SlotModeWrapper`、`ObservationBuilder`、`ActionTranslator`、`RewardSystem`、`TerminationManager`）。

---

## 13. 立即可做的下一步

1. 确认许可证策略（BlueSky GPL-3.0）——**开工前必须定**。
2. 执行 Task 0.1 → 0.4（建仓、探针、隔离验证、最小骨架）。
3. 把 M0 探针结论写进 `docs/decisions.md`，据此冻结/修订 D1、D2、D5。
4. 写 M1 细粒度计划 `docs/plans/<日期>-M1-adapter.md`，进入正式开发。

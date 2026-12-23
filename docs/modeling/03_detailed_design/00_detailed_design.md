# BlueSky-PettingZoo 详细设计说明书

**阶段：** 详细设计（Detail Design）
**输入：** `01_requirements/`（10 张需求模型）、`02_architecture/`（8 张体系结构模型）、[实施计划](../../plans/2026-12-20-bluesky-pettingzoo-plan.md)（D1~D10 决策）
**输出：** 本文档 + 14 张详细设计 UML 图（图 20~33）+ 阶段二新增 5 张（图 41~45，见 §9）

---

## 0. 本阶段的三项任务与对应产出

| 任务 | 产出 |
| --- | --- |
| 为每个子系统分配分析类或功能 | §1 分配表 |
| 创建一组设计类或构件 | §2 设计类清单 + 图 20~28 |
| 定义每个设计类的方法（接口与算法） | §3 方法签名、§4 关键算法 + 图 29~33 |

**相对体系结构阶段的三处修正：**

1. **动作掩码的时机**：一次 `step()` 涉及两个时刻的状态。上一步末尾缓存的快照 `S_t` 是本步决策时刻状态；本步推进后只取一次新快照 `S_next`。本步动作的校验与裁剪使用 `mask(S_t)`；本步返回的 `infos[agent]["action_mask"]` 必须基于 `S_next`（供下一步选择动作）。每步仍只调用一次 `engine.snapshot()`，但分别对 `S_t` 与 `S_next` 各计算一次掩码。
2. **返回字典与生命周期**：`step()` 返回的五个字典，其键集合等于**本步行动 Agent（acting，含本步终止者）∪ 本步新激活 Agent（activated）**。acting 中终止者以 `termination/truncation = True` 返回后从 `env.agents` 移除；activated 以初始观测、零奖励、未终止返回并加入 `env.agents`，下一步开始提交动作。这满足 PettingZoo Parallel API 对返回键集合与 `env.agents` 的校验。
3. **快照补充飞行意图列**：`target_*`、`wp_*`、`dist_to_goal`、`progress`、`planned_elapsed` 进入 `StateSnapshot`，保证观测、动作、奖励、终止只读快照即可工作，不需要直接访问引擎或场景对象。

---

## 1. 子系统与分析类分配

分配原则：**按"变化原因"聚类**——同一类变化原因的功能放进同一子系统，使修改局部化。`core` 内部分为 `core.types`（纯数据结构与协议接口）与 `core.env`（门面与调度），避免插件包与门面包之间出现包级依赖环。

| 子系统 | 承接的分析类 / 功能 | 分配的设计类 | 变化原因 |
| --- | --- | --- | --- |
| `config` | 配置加载、校验、默认值、组件装配 | `EnvConfig`、`ConfigSchema`、`ComponentRegistry`、`load_config()` | 新增配置项 |
| `core` | 环境门面、同步时钟、事件通道、共享数据类型 | `BlueSkyParallelEnv`、`SimClock`、`EventBus`、`StateSnapshot`、`Event`、`ActionMask`、`CommandBatch`、`EngineAdapter`(协议)、`ScenarioProvider`(协议) | 接口语义变化 |
| `agents` | Agent 生命周期、ID 池、Aircraft↔Agent 映射 | `AgentManager`、`AgentRecord`、`AgentState` | 生命周期规则变化 |
| `observations` | 自身状态、K 近邻、CPA/TCPA、归一化 | `ObservationBuilder`(抽象)、`KnnObservationBuilder`、`CpaCalculator`、`FeatureNormalizer`、`NeighborSelector`、`ObservationConfig` | 观测特征变化 |
| `actions` | 动作→指令、掩码、性能边界裁剪 | `ActionTranslator`(抽象)、`DeltaActionTranslator`、`PerformanceLimits`、`ActionMaskBuilder` | 动作语义变化 |
| `rewards` | 分项奖励、权重、individual/shared 混合 | `RewardSystem`(抽象)、`WeightedRewardSystem`、`RewardTerm`(抽象) 及 5 个具体项 | 奖励设计变化 |
| `termination` | 终止/截断判定与原因 | `TerminationManager`(抽象)、`RuleTerminationManager`、`TerminationReason` | 终止规则变化 |
| `scenarios` | 场景规格、生成、指纹、注册 | `ScenarioSpec`、`FlightPlanSpec`、`Waypoint`、`ScenarioInstance`、`ScenarioGenerator`(抽象)、3 个具体场景、`ScenarioRegistry` | 新增场景 |
| `bluesky_adapter` | 引擎初始化、指令下发、状态读取、单位换算、清理 | `BlueSkyAdapter`、`UnitConverter`、`CommandFactory`、`StateReader`、`EngineLifecycle`、`AircraftSpec` | 引擎版本变化 |
| `recording` | 轨迹、事件、确定性重放 | `Recorder`、`TrajectoryStore`、`EventLog`、`Replayer` | 记录格式变化 |
| `evaluation` | 安全事件、指标统计、导出 | `Evaluator`、`SafetyMonitor`、`MetricsAggregator`、`Exporter` | 指标定义变化 |
| `wrappers` | 槽位模式、统计包装 | `SlotModeWrapper`、`StatsWrapper` | 框架兼容需求 |
| `baselines` | 随机与规则基线 | `Policy`(抽象)、`RandomPolicy`、`RuleBasedPolicy` | 新增基线 |
| `marl` | 网络、采样缓冲、PPO 训练 | `ActorNetwork`、`CentralizedCritic`、`RolloutBuffer`、`PPOTrainer`、`IPPOTrainer`、`MAPPOTrainer` | 算法变化 |

---

## 2. 设计类清单与职责

### 2.1 core

| 类 | 职责 | 不负责 |
| --- | --- | --- |
| `BlueSkyParallelEnv` | 实现 PettingZoo Parallel API；按固定顺序编排一次决策周期；维护 `possible_agents` / `agents` / 空间字典 / `metadata` | 任何业务计算（观测、奖励、终止） |
| `SimClock` | 维护 `dt_sim`、`decision_interval`、`n_substeps`、`step_count`；强制整数倍约束；提供 `sim_time()` | 推进引擎 |
| `EventBus` | 收集引擎事件并在决策边界统一分发给订阅者（`AgentManager`、`Recorder`） | 解释事件语义 |
| `EngineAdapter`(Protocol) | 定义引擎抽象：`reset` / `create_aircraft` / `apply_commands` / `advance` / `snapshot` / `close` | 任何 BlueSky 细节 |
| `ScenarioProvider`(Protocol) | `list_scenarios` / `build(name, seed, overrides)` / `fingerprint(instance)` | 场景生成算法 |
| `StateSnapshot` | 每步唯一状态视图（SoA 数组），含运动状态与飞行意图列 | 任何可变行为 |

### 2.2 agents

| 类 | 职责 |
| --- | --- |
| `AgentManager` | 持有 ID 池（`possible_agents`）、Aircraft↔Agent 映射、活动表、待激活表；`initialize` 激活 `entry_time <= 0` 的航班；消费事件更新生命周期；`newly_activated()` 返回本步末尾新激活列表；提供 `active_ids()` 与快照下标映射 |
| `AgentRecord` | 单个 Agent 的记录：`agent_id`、`aircraft_id`、`state`、`activated_at`、`terminated_at`、`reason` |
| `AgentState` | 枚举：`PENDING` / `ACTIVE` / `TERMINATED` |

### 2.3 observations

| 类 | 职责 |
| --- | --- |
| `ObservationBuilder`(抽象) | 定义 `space()` / `feature_names()` / `build(snap, active_ids)` |
| `KnnObservationBuilder` | 自身特征（`F_own = 13`）+ K 近邻（`F_nb = 11`）+ mask 的默认实现；候选邻机排除自身、非活动飞机与感知范围外飞机 |
| `CpaCalculator` | 向量化计算两两 CPA / TCPA，处理退化情形，保证无 inf/nan；`in_window` 使用归一化前的物理量判定 |
| `NeighborSelector` | 按风险评分（默认 CPA/TCPA，可配为纯距离）选出 K 个有效邻机；无效候选风险置负无穷 |
| `FeatureNormalizer` | 按配置尺度归一化并 clip 到 [-1, 1]，统计越界次数 |
| `ObservationConfig` | `EnvConfig.observation` 节解析后的类型化配置 |

### 2.4 actions

| 类 | 职责 |
| --- | --- |
| `ActionTranslator`(抽象) | 定义 `space()` / `translate(actions, snapshot)` / `mask(snapshot)` |
| `DeltaActionTranslator` | 增量语义：目标值 = 当前目标值 + 动作增量；单位 SI（航向用度） |
| `PerformanceLimits` | 速度、高度、垂直速率、转向率的上下界（配置驱动） |
| `ActionMaskBuilder` | 生成按维度的 `ActionMask`：`mask_hdg[N,5]`、`mask_spd[N,3]`、`mask_vs[N,3]`，`int8` 取值 0/1；单个 Agent 以三元组 `(int8[5], int8[3], int8[3])` 写入 `infos`，可直接传入 `MultiDiscrete.sample(mask=...)` |
| `ActionMask` | SoA 掩码容器，提供 `for_agent(i)` 返回单元组 |

### 2.5 rewards

| 类 | 职责 |
| --- | --- |
| `RewardSystem`(抽象) | 定义 `compute(snap, prev, events, active_ids, actions) -> (rewards, terms)` |
| `WeightedRewardSystem` | 加权求和 + individual/shared 混合（λ 可配），输出可解释分项；仅对本步行动 Agent 计算，新激活 Agent 奖励为 0 |
| `RewardTerm`(抽象) | 定义 `name` 与 `compute(snap, prev, events, idx, actions) -> ndarray` |
| `SafetyTerm` | 水平与垂直间隔同时不足的 hinge 惩罚、冲突窗口指数惩罚、碰撞事件大额惩罚（碰撞惩罚仅在此处计一次） |
| `EfficiencyTerm` | 基于 `sim_time - planned_elapsed` 的延误增量惩罚，以及基于 `xtrack_error` 的航迹横向偏离惩罚 |
| `ProgressTerm` | potential-based shaping，`phi = -dist_to_goal / d_max` |
| `ManeuverTerm` | 动作变化惩罚；持有 `_prev_action`，通过 `actions` 与本步动作比较 |
| `TerminalTerm` | 到达目标航点给 `+r_goal`；碰撞惩罚不在此重复计入 |

### 2.6 termination

| 类 | 职责 |
| --- | --- |
| `TerminationManager`(抽象) | 定义 `judge(snap, events, active_ids, activated_at) -> (terminations, truncations, reasons)` |
| `RuleTerminationManager` | 基于事件与阈值的默认实现；累计 LoS 持续时长；依据 `activated_at` 判定任务超时 |
| `TerminationReason` | 枚举：`COMPLETED` / `LEFT_AIRSPACE` / `COLLISION` / `LOSS_OF_SEPARATION` / `TIMEOUT` / `ENGINE_ERROR` |

### 2.7 scenarios / bluesky_adapter / recording / evaluation / wrappers / baselines / marl

| 子系统 | 关键设计类职责 |
| --- | --- |
| `scenarios` | `ScenarioSpec` 承载全部场景参数（含 `seed`、`flights`、`randomize`），支持 YAML 保存与加载；`ScenarioGenerator` 按 `spec.seed` 生成 `ScenarioInstance`；`ScenarioRegistry` 按名字装配；`fingerprint(instance)` 产出可复现校验值（覆盖规格与生成航班） |
| `bluesky_adapter` | `EngineLifecycle` 管理单进程单实例；`CommandFactory` 把目标值转成引擎指令；`StateReader` 批量读数组并投影到局部平面坐标；`UnitConverter` 是唯一单位换算点；`AircraftSpec` 携带航路与初始状态 |
| `recording` | `Recorder` 实现 `MetricsSink` 并订阅 `EventBus`；`TrajectoryStore` 以 `[T, N]` 数组存轨迹；`EventLog` 存事件；`Replayer` 用 `场景 + 动作序列` 精确重建 episode |
| `evaluation` | `SafetyMonitor` 独立于奖励计算间隔与安全事件（仅统计 active 飞机）；`MetricsAggregator` 做多种子统计；`Exporter` 输出 CSV/JSON/NPZ |
| `wrappers` | `SlotModeWrapper` 让 `agents` 恒等于 `possible_agents`；`StatsWrapper` 汇总 episode 统计 |
| `baselines` | `Policy` 抽象 `act(obs, mask)`；`RandomPolicy`；`RuleBasedPolicy`（航路跟随 + CPA/TCPA 阈值避让） |
| `marl` | `ActorNetwork` 参数共享；`CentralizedCritic` 供 MAPPO 使用；`RolloutBuffer` 支持 mask、termination/truncation 分离与全局状态；`PPOTrainer` 及 IPPO/MAPPO 两个变体 |

---

## 3. 方法定义：接口签名

> 约定：所有数组为 numpy；`N` 为 ID 池容量，`M` 为当前引擎内飞机数，`K` 为邻机数，`T` 为 episode 步数，`S` 为全局状态维度。配置与对外接口统一采用国际单位制：位置与高度用 m，速度与垂直速度用 m/s，时间用 s，航向用度；航空单位只出现在注释与 `UnitConverter` 中。

### 3.1 `core`

```python
class BlueSkyParallelEnv(ParallelEnv):
    possible_agents: list[str]              # 固定不变
    agents: list[str]                       # 每步更新
    observation_spaces: dict[str, gym.Space]  # 按 agent 缓存，返回同一对象
    action_spaces: dict[str, gym.Space]       # 按 agent 缓存，返回同一对象
    metadata: dict                            # name / render_modes / is_parallelizable

    def reset(self, seed: int | None = None,
              options: dict | None = None) -> tuple[dict, dict]: ...
    def step(self, actions: dict[str, np.ndarray]
             ) -> tuple[dict, dict, dict, dict, dict]: ...
    def state(self) -> np.ndarray: ...                 # CTDE 全局状态
    def observation_space(self, agent: str) -> gym.Space: ...
    def action_space(self, agent: str) -> gym.Space: ...
    def render(self) -> None: ...
    def close(self) -> None: ...


class SimClock:
    dt_sim: float; decision_interval: float; n_substeps: int; step_count: int
    def validate(self) -> None: ...        # 整数倍约束，不满足抛 ValueError
    def advance(self) -> None: ...         # step_count += 1
    def sim_time(self) -> float: ...       # step_count * decision_interval


class EventBus:
    def subscribe(self, subscriber: EventSubscriber) -> None: ...
    def dispatch(self, events: list[Event]) -> None: ...
    def clear(self) -> None: ...


class EngineAdapter(Protocol):
    def reset(self, seed: int | None) -> None: ...        # 清空交通并归零，可重复调用
    def create_aircraft(self, spec: AircraftSpec) -> None: ...
    def apply_commands(self, batch: CommandBatch) -> None: ...
    def advance(self, dt: float) -> list[Event]: ...
    def snapshot(self) -> StateSnapshot: ...
    def close(self) -> None: ...


class StateSnapshot:                        # SoA
    sim_time: float; ids: list[str]
    x, y, alt, gs, hdg, vs: np.ndarray     # float64[N]
    active: np.ndarray                     # bool[N]
    target_hdg, target_spd, target_alt, target_vs: np.ndarray
    wp_x, wp_y, wp_alt: np.ndarray
    dist_to_goal, progress, planned_elapsed, xtrack_error: np.ndarray
    def index_of(self, agent_id: str) -> int: ...
    def indices_of(self, agent_ids: list[str]) -> np.ndarray: ...   # int64[A]
    def subset(self, index_array: np.ndarray) -> "StateSnapshot": ...
```

> `reset(seed, options)` 的 `options` 允许携带场景名与覆盖参数；未识别的键忽略，不报错（`parallel_api_test` 会传入任意 `options`）。`reset` 返回初始活动 Agent 的观测与 `infos`（含 `action_mask`，基于 `S_0`）。`step` 前置条件为 `env.agents` 非空。

### 3.2 `agents`

```python
class AgentManager:
    def initialize(self, scenario: ScenarioInstance) -> None: ...   # 激活 entry_time <= 0 的航班
    def apply_events(self, events: list[Event], sim_time: float) -> None: ...
    def on_events(self, events: list[Event], sim_time: float) -> None: ...  # EventSubscriber 入口
    def newly_activated(self) -> list[str]: ...                     # 本步末尾新激活
    def active_ids(self) -> list[str]: ...
    def is_active(self, agent_id: str) -> bool: ...
    def index_of(self, agent_id: str) -> int: ...                   # 快照数组下标
    def record_of(self, agent_id: str) -> AgentRecord: ...
    def reason_of(self, agent_id: str) -> str | None: ...
```

### 3.3 `observations`

```python
class ObservationBuilder(ABC):
    @abstractmethod
    def space(self) -> gym.Space: ...
    @abstractmethod
    def feature_names(self) -> list[str]: ...
    @abstractmethod
    def build(self, snap: StateSnapshot,
              active_ids: list[str]) -> dict[str, np.ndarray]: ...


class CpaCalculator:
    horizon: float; d_max: float; sep_horizontal: float; eps: float
    def compute(self, rel_pos: np.ndarray, rel_vel: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...   # cpa_n, tcpa_n, in_window


class NeighborSelector:
    criterion: str                          # "risk"（默认）或 "distance"
    def score(self, dx, dy, dz, cpa_n, tcpa_n, in_window) -> np.ndarray: ...
    def select(self, risk: np.ndarray, valid: np.ndarray, k: int
               ) -> tuple[np.ndarray, np.ndarray]: ...                 # index, mask


class FeatureNormalizer:
    def transform(self, raw: np.ndarray) -> np.ndarray: ...
    def out_of_range_count(self) -> int: ...
```

### 3.4 `actions`

```python
class ActionTranslator(ABC):
    @abstractmethod
    def space(self) -> gym.Space: ...                       # MultiDiscrete([5, 3, 3])
    @abstractmethod
    def translate(self, actions: dict[str, np.ndarray],
                  snap: StateSnapshot) -> CommandBatch: ...
    @abstractmethod
    def mask(self, snap: StateSnapshot) -> ActionMask: ...


class ActionMask:                           # SoA
    mask_hdg: np.ndarray                    # int8[N, 5]
    mask_spd: np.ndarray                    # int8[N, 3]
    mask_vs: np.ndarray                     # int8[N, 3]
    def for_agent(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
    # for_agent(i) 返回 (int8[5], int8[3], int8[3])，1 表示允许，0 表示屏蔽
```

### 3.5 `rewards`

```python
class RewardTerm(ABC):
    name: str
    @abstractmethod
    def compute(self, snap: StateSnapshot, prev: StateSnapshot,
                events: list[Event], idx: np.ndarray,
                actions: ActionBatch) -> np.ndarray: ...   # (N,)


class RewardSystem(ABC):
    @abstractmethod
    def compute(self, snap, prev, events, active_ids, actions
                ) -> tuple[dict[str, float], dict[str, dict[str, float]]]: ...
    def term_names(self) -> list[str]: ...
```

### 3.6 `termination` / `scenarios` / `recording` / `evaluation` / `marl`

```python
class TerminationManager(ABC):
    @abstractmethod
    def judge(self, snap, events, active_ids, activated_at: dict[str, float]
              ) -> tuple[dict[str, bool], dict[str, bool], dict[str, str | None]]: ...


class ScenarioSpec:                         # 支持 to_yaml / from_yaml
    name: str; seed: int; n_aircraft: int; density: str; difficulty: str
    randomize: bool; bounds: AirspaceBounds; flights: list[FlightPlanSpec]


class ScenarioRegistry:
    def register(self, name: str, generator: ScenarioGenerator) -> None: ...
    def list_scenarios(self) -> list[str]: ...
    def build(self, name: str, seed: int, **overrides) -> ScenarioInstance: ...
    def fingerprint(self, instance: ScenarioInstance) -> str: ...


class Recorder:                     # 实现 MetricsSink，订阅 EventBus
    def on_events(self, events: list[Event], sim_time: float) -> None: ...
    def on_step(self, snap, obs, rewards, terms, terminations, truncations, infos) -> None: ...
    def on_episode_end(self, record: EpisodeRecord) -> None: ...
    def flush(self) -> None: ...


class Replayer:
    def replay(self, scenario: ScenarioInstance,
               action_log: list[dict]) -> EpisodeRecord: ...
    # EpisodeRecord.action_log 每项含 sim_time、提交时刻、执行时刻、原始动作、实际执行动作与 clipped 标记


class SafetyMonitor:                # 独立于奖励，仅统计 active 飞机
    def update(self, snap: StateSnapshot) -> None: ...
    def events(self) -> list[Event]: ...
    def summary(self) -> dict: ...           # 碰撞数、LoS 数、最小间隔


class RolloutBuffer:
    obs_own: np.ndarray                 # float32[T, N, F_own]
    obs_neighbors: np.ndarray           # float32[T, N, K, F_nb]
    obs_neighbor_mask: np.ndarray       # bool[T, N, K]
    state: np.ndarray                   # float32[T, S]，仅 MAPPO 写入
    actions: np.ndarray                 # int64[T, N, 3]
    logp, values, rewards, advantages, returns: np.ndarray   # float32[T, N]
    terminations, truncations, valid: np.ndarray             # bool[T, N]
    def add(self, obs, actions, logp, rewards, terminations, truncations,
            valid, values, state) -> None: ...
    def compute_gae(self, gamma: float, lam: float) -> None: ...
    def minibatches(self, batch_size: int): ...
    def clear(self) -> None: ...


class PPOTrainer:
    gamma, lam, clip_eps, lr: float
    epochs, minibatch_size: int
    c_v, c_e, max_grad_norm: float
    def collect(self, envs: list, steps: int) -> RolloutBuffer: ...
    def update(self, buffer: RolloutBuffer, epochs: int) -> dict: ...
    def evaluate(self, env, seeds: list[int]) -> dict: ...
    def save(self, path: str) -> None: ...
    def load(self, path: str) -> None: ...
```

---

## 4. 关键算法

### 4.1 一次决策周期（`BlueSkyParallelEnv.step`）

```text
输入：actions: dict[agent_id -> action]
前置：self.agents 非空（episode 已结束时应调用 reset）；self._snap 为上一步末尾缓存的 S_t

1  acting = list(self.agents)                          # 本步行动 Agent
2  校验：set(actions) == set(acting)；每个动作 in action_space(agent)
       不满足 -> 抛异常（不静默修正）
3  mask_t = translator.mask(S_t)                       # 本步动作裁剪用决策时刻掩码
4  cmds   = translator.translate(actions, S_t)         # 增量 + 裁剪，记录 clipped
   actions_batch = ActionBatch.from_dict(actions, acting)   # 供奖励项使用
5  engine.apply_commands(cmds)                         # 同一仿真时刻统一下发
6  events = []
   for i in 1..clock.n_substeps:
       for flight in scenario.flights:                 # 按进入时刻创建飞机
           if not created and flight.entry_time <= engine.sim_time + dt_sim:
               engine.create_aircraft(spec); created.add(id)
               events.append(AircraftEntered(id, sim_time))
       events += engine.advance(clock.dt_sim)          # 事件只累积，不提前返回
7  event_bus.dispatch(events)                          # AgentManager 更新生命周期；Recorder 记录
8  S_next = engine.snapshot()                          # 本步唯一一次新快照
9  activated = agent_manager.newly_activated()         # 本步末尾新激活（仅当 episode 未结束）
10 mask_next = translator.mask(S_next)                 # 供下一步决策的掩码
11 obs = obs_builder.build(S_next, acting + activated) # 终止者保留末次状态，新激活者取当前状态
12 rewards, terms = reward.compute(S_next, S_t, events, acting, actions_batch)
       # 仅计算 acting；新激活 Agent 奖励 0、分项全 0
13 term, trunc, reasons = termination.judge(S_next, events, acting, activated_at)
       # 仅判定 acting；新激活 Agent 为 False / None
14 infos = {a: {reward_terms, termination_reason, action_mask: mask_next[a],
               action_clipped, newly_activated: a in activated} for a in acting + activated}
15 self.agents = [a for a in acting if not (term[a] or trunc[a])] + activated
16 clock.advance(); self._snap = S_next
17 断言 clock.sim_time() == clock.step_count * decision_interval
18 返回 (obs, rewards, term, trunc, infos)，键集合 = acting ∪ activated
```

复杂度：O(N·M) 主导（观测构建），引擎推进 O(n_substeps)。

**PettingZoo 对齐要点：** 返回字典键集合 = 本步行动 Agent（含本步终止者）∪ 新激活 Agent，恰好等于测试中的 `live_agents`；`env.agents` 在返回前更新为"未终止的 acting ∪ activated"；终止 Agent 不会在后续步骤复活。

### 4.2 观测构建（`KnnObservationBuilder.build`）

```text
输入：snap S, active_ids (长度 A)
1  idx = S.indices_of(active_ids)                      # (A,) 向量化查表，不经过 AgentManager
2  own = concat(
       (x - ref_x)/sx, (y - ref_y)/sy, alt/sa, gs/sv,
       sin(hdg), cos(hdg), vs/svs,
       dist_to_next_wp/sd, bearing_error/sa_ang,
       hdg_error/sa_ang, spd_error/sv, alt_error/sa,
       progress)                                       # (A, 13) = F_own
3  速度向量：vx = gs * cos(hdg), vy = gs * sin(hdg)    # 由极坐标转直角坐标
4  相对量（一次广播，禁双层循环）：
       dx = x[None,:] - x[idx][:,None]                 # (A, M)
       dy = y[None,:] - y[idx][:,None]
       dz = alt[None,:] - alt[idx][:,None]
       dvx = vx[None,:] - vx[idx][:,None]
       dvy = vy[None,:] - vy[idx][:,None]
       dvz = vs[None,:] - vs[idx][:,None]
5  cpa_n, tcpa_n, in_window = CpaCalculator.compute(rel_pos, rel_vel)   # (A, M)
6  valid[i,j] = active[j] & (j != i) & (hypot(dx,dy) <= obs_range)
       # 排除自身、非活动飞机与感知范围外飞机
7  risk = NeighborSelector.score(dx, dy, dz, cpa_n, tcpa_n, in_window)
   risk = where(valid, risk, -inf)
8  order = argpartition(-risk, K)[:K] 后按 risk 降序排序  # (A, K)
9  neighbors[i,j] = 特征[i, order[i,j]] if valid[i, order[i,j]] else 0
   mask[i,j] = valid[i, order[i,j]]                    # 填充位标记
10 邻机特征 F_nb = 11：dx, dy, dz, dvx, dvy, dvz,
       sin(dhdg), cos(dhdg), cpa_n, tcpa_n, in_window
11 归一化 + clip 到 [-1, 1]；统计越界次数写入 info
12 返回 {agent_id: {"own", "neighbors", "neighbor_mask"}}
```

复杂度：O(A·M) 广播 + O(A·M) 选择；内存 O(A·M)，N=50 时约 2500 单元，可接受。

### 4.3 CPA / TCPA（`CpaCalculator.compute`）

```text
输入：rel_pos (A,M,2), rel_vel (A,M,2)；使用属性 horizon, d_max, sep_horizontal, eps
1  vv = rel_vel · rel_vel                              # (A,M)
2  平行/静止判定：vv < eps  -> tcpa = 0, cpa = |rel_pos|
3  否则：tcpa = -(rel_pos · rel_vel) / vv
4  已过最近点：tcpa < 0 -> tcpa_clip = 0, cpa = |rel_pos|
   否则：cpa = |rel_pos + rel_vel * tcpa|
5  归一化：tcpa_n = clip(tcpa_clip / horizon, 0, 1)
            cpa_n  = clip(cpa / d_max, 0, 1)
6  in_window = (tcpa > 0) & (tcpa < horizon) & (cpa < sep_horizontal)
       # 使用归一化前的物理 cpa 与 tcpa 判定
7  返回 cpa_n, tcpa_n, in_window
```

不变式：输出不含 inf / nan（单元测试覆盖 vv≈0、tcpa<0、两机重合三种退化情形）。

### 4.4 动作翻译与掩码（`DeltaActionTranslator`）

```text
配置（SI）：heading_delta = [-20, -5, 0, +5, +20] 度（保持索引 2）
            speed_delta   = [-10, 0, +10] m/s（保持索引 1）
            vs_delta      = [-7.5, 0, +7.5] m/s（约 ±1500 ft/min，保持索引 1）

translate(actions, S_t):
  target = current_target + delta[action_idx]          # current_target 来自 S_t 的 target_* 列
  clipped = target != clip(target, limits)
  返回 CommandBatch(target_hdg, target_spd, target_vs, clipped)

mask(S_t):
  heading: 恒可用（转向受 turn_rate 限制而非硬边界）
  speed:   target_spd >= v_max -> 屏蔽加速；target_spd <= v_min -> 屏蔽减速
  vertical: alt >= alt_ceiling -> 屏蔽爬升；alt <= alt_floor -> 屏蔽下降
  保持动作恒可用（避免整维被屏蔽后采样回退到非保持动作）
  返回 ActionMask（int8 0/1）；for_agent(i) 得到 (int8[5], int8[3], int8[3])
```

**掩码时机：** `reset` 返回的 `action_mask = mask(S_0)`；`step` 返回的 `action_mask = mask(S_next)`，写入 `infos[agent]["action_mask"]`，其格式可直接作为 `MultiDiscrete.sample(mask=...)` 的入参（Gymnasium 要求按维度的 `int8` 数组元组）。本步动作裁剪使用 `mask(S_t)`。

### 4.5 奖励计算（`WeightedRewardSystem`）

```text
输入：S_next, S_t, events, acting, actions_batch
1  r_ind[i] = Σ_k w_k * term_k.compute(S_next, S_t, events, idx, actions)[i]
2  r_shared = mean(r_ind)                              # 仅在 acting 上取均值
3  r_final[i] = (1-λ) * r_ind[i] + λ * r_shared         # λ ∈ [0,1] 配置
4  terms[i] = {term_k.name: w_k * term_k[i]}
5  断言 |Σ terms[i] - r_ind[i]| < 1e-6                   # 可解释性校验
6  新激活 Agent：r_final = 0.0，terms 各项为 0

SafetyTerm：     d_h < d_sep_h 且 d_v < d_sep_v -> -(d_sep_h - d_h)/d_sep_h
                 in_window -> -α * exp(-cpa / d_sep_h)
                 碰撞事件 -> -C_collision（仅此处计一次）
ProgressTerm：   φ(s) = -dist_to_goal(s) / d_max
                 r = γ * φ(S_next) - φ(S_t)              # potential-based，策略不变性
ManeuverTerm：   r = -β * 1[actions[i] != prev_action[i]]（任一维度变化即计 1）
                 prev_action 按 Agent 保存在 _prev_action，首次决策视为保持
EfficiencyTerm： delay = sim_time - planned_elapsed
                 r = -(delay_next - delay_prev) / scale_delay - xtrack_error / scale_xtrack
TerminalTerm：   TaskCompleted 事件 -> +R_goal（碰撞惩罚由 SafetyTerm 统一计入，不重复）
```

### 4.6 Agent 生命周期（`AgentManager`）

```text
initialize(scenario):
  为每个航班分配稳定 Agent ID（ID 池顺序固定，possible_agents 不变）
  entry_time <= 0 的航班：创建飞机并立即置为 ACTIVE，记录 activated_at = 0

apply_events(events, sim_time):
1  newly_activated = []
2  for e in events:
     AIRCRAFT_ENTERED  -> pending.add(agent)             # 只登记，不立即激活
     TASK_COMPLETED    -> terminate(agent, COMPLETED)
     AIRCRAFT_LEFT     -> terminate(agent, LEFT_AIRSPACE)
     COLLISION         -> terminate(agent, COLLISION)
3  for agent in pending:
     若未被终止且 episode 未结束 -> activate(agent, sim_time); newly_activated.append(agent)
4  更新 active 表；possible_agents 永不改变

语义：进入的飞机在本步末尾激活，本步返回值中携带其初始观测、零奖励、未终止
     下一步开始时才提交动作
     终止的 Agent 以 termination/truncation=True 出现在本步返回值中，随后从 env.agents 移除
```

事件来源：`AircraftEntered` 由环境按进入计划创建飞机时产生；`AircraftLeft`、`TaskCompleted`、`CollisionDetected` 由适配层 `advance` 返回；`SeparationLost` 由安全监控与终止判定基于快照产生。

仿真推进由 `advance(dt)` 显式驱动，决策间隔之间不调用 `advance` 即保持暂停（FR-005）；适配层锁定单一 BlueSky 版本，通过契约测试管理兼容性（FR-009）。

### 4.7 终止与截断（`RuleTerminationManager.judge`）

```text
输入：snap, events, active_ids, activated_at
1  逐事件置位：COLLISION / TASK_COMPLETED / AIRCRAFT_LEFT -> termination（对应原因）
2  基于快照累计每个活动 Agent 的 LoS 持续时长：
     若 d_h < sep_h 且 d_v < sep_v 则累加 decision_interval，否则清零
     超过 los_tolerance -> termination(LOSS_OF_SEPARATION)
3  sim_time - activated_at[agent] > task_timeout -> truncation(TIMEOUT)
4  若 sim_time >= max_episode_time 或 所有 possible_agents 均已终止/截断：
     episode 结束；本步仍在活动且未终止的 Agent 全部置 truncation(TIMEOUT)
5  termination 与 truncation 互斥，终止优先
6  返回 (terminations, truncations, reasons)，键覆盖 acting
```

**场景不变式：** 场景校验要求首个航班 `entry_time = 0`、全部进入时刻早于 `max_episode_time`、进入时刻为 `dt_sim` 整数倍，且生成结果在结束前不出现"无活动 Agent"的空窗（Dense 生成器通过进入间隔上界小于最短预计飞行时长保证），从而避免 `env.agents` 在 episode 结束前为空。

### 4.8 安全监控（`SafetyMonitor`，独立于奖励）

```text
update(S):
  仅取 active 为 True 的飞机
  d_h = 两两水平距离（向量化）        d_v = |alt_i - alt_j|
  los   = (d_h < sep_h) & (d_v < sep_v)
  crash = (d_h < col_h) & (d_v < col_v)
  事件按 (i, j) 去重；持续更新 min_separation
summary(): {collision_count, los_count, conflict_rate, min_separation}

设计约束：本模块不读取任何奖励数据，判定阈值来自配置
```

### 4.9 场景生成与指纹

```text
generate(spec):
  rng = np.random.default_rng(spec.seed)
  for i in range(spec.n_aircraft):
     航路几何 = 基准几何 + rng 抖动（角度/位置/进入时间/速度）
     进入时间量化到 dt_sim 整数倍
  flights = [...]
  fingerprint = sha256(canonical_json(spec_fields + flights))[:16]
  返回 ScenarioInstance(spec, flights, fingerprint)

validate(spec):
  飞机数 <= ID 池容量；decision_interval / dt_sim 为正整数
  首个 entry_time == 0；所有 entry_time >= 0 且 < max_episode_time
  全部进入时刻为 dt_sim 整数倍；数值均为 SI 单位
  生成结果不存在活动 Agent 空窗

复现保证：相同 spec（含 seed）-> 相同 flights -> 相同 fingerprint -> 相同初始场景
指纹同时覆盖规格与生成航班，可检测生成器行为变化
```

### 4.10 规则基线（`RuleBasedPolicy.act`）

```text
1  目标航向 = 当前航向 + 观测中的航向误差（等价于下一航点方位角）
2  取最近风险邻机：若 tcpa < T_warn 且 cpa < d_sep：
      在 {左转, 右转} 中选使 cpa 更大的方向
      若水平调整后 cpa 仍 < d_sep 且垂直间隔小 -> 爬升或下降
3  速度：默认保持；tcpa 很小时减速
4  返回动作索引，并遵守 action_mask
```

定位：合理基线，不是稻草人——在 Crossing 场景应零碰撞完成。

### 4.11 PPO 更新（`PPOTrainer.update`）

```text
1  buffer.compute_gae(gamma, lam)                       # valid 为 False 的槽位不参与
     δ_t = r_t + γ * V(s_{t+1}) * (1 - termination_t) - V(s_t)
     truncation 不阻断 bootstrap（用 V(s_next) 估值），但优势不跨 truncation 传播
     termination 不 bootstrap，且优势不跨 termination 传播（不污染下一 episode）
2  for epoch in 1..epochs:
     for batch in buffer.minibatches(minibatch_size):
        ratio = exp(logp_new - logp_old)
        loss_pi = -min(ratio*A, clip(ratio, 1-ε, 1+ε)*A)
        loss_v  = (V - R)^2
        loss    = loss_pi + c_v * loss_v - c_e * entropy
        反向传播 + 梯度裁剪 max_grad_norm
3  IPPO：critic_input = local_obs，V 用局部观测，由 ActorNetwork 价值头输出
   MAPPO：critic_input = global_state，V 用 env.state()，由 CentralizedCritic 输出
4  参数共享：所有 Agent 共用一套 Actor 权重
5  奖励缩放：r_t 进入 buffer 前乘以 reward_scale（默认 0.02），使价值目标量级为 O(1)，
   避免大额惩罚/到达奖励（±50~100）使价值回归主导共享主干
6  训练循环（run_training）：每次 rollout 递增场景种子（seed + rollout_idx），
   避免过拟合到单一几何构型；评估使用独立的固定种子集
7  checkpoint 保存模型、优化器状态与配置
```

---

## 5. 配置默认值（首版）

> 配置与内部接口统一采用国际单位制；括号内为航空单位等价说明，仅用于阅读与论文对照，不参与计算。

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `dt_sim` | 0.1 s | 引擎仿真步长 |
| `decision_interval` | 5 s | 决策间隔，必须是 `dt_sim` 整数倍 |
| `K` | 5 | 邻机数量 |
| `observation_range` | 40000 m（约 21.6 NM） | 邻机感知范围 |
| `F_own` / `F_nb` | 13 / 11 | 自身与单邻机特征维度 |
| `sep_horizontal` / `sep_vertical` | 9260 m（5 NM）/ 305 m（1000 ft） | 失去间隔判定阈值 |
| `collision_horizontal` / `collision_vertical` | 926 m（0.5 NM）/ 61 m（200 ft） | 碰撞判定阈值 |
| `horizon` | 300 s | CPA/TCPA 预测时域 |
| 动作空间 | `MultiDiscrete([5, 3, 3])` | 航向 / 速度 / 垂直，保持索引 `(2, 1, 1)` |
| `heading_delta` | `[-20, -5, 0, 5, 20]` 度 | 增量语义 |
| `speed_delta` | `[-10, 0, 10]` m/s | 增量语义 |
| `vs_delta` | `[-7.5, 0, 7.5]` m/s（约 ±1500 ft/min） | 增量语义 |
| `reward_lambda` | 0.0 | 0 = 纯 individual，1 = 纯 shared |
| `reward.weights` | 5 项均为 1.0 | safety / efficiency / progress / maneuver / terminal |
| `safety.alpha` / `c_collision` | 0.05 / 100 | 冲突窗口指数惩罚系数 / 碰撞一次性惩罚 |
| `efficiency.scale_delay` / `scale_xtrack` | 300 s / 100000 m | 延误增量与横向偏离归一化尺度 |
| `progress.d_max` / `gamma` | 20000 m / 0.99 | 势函数归一化尺度与折扣 |
| `maneuver.beta` | 0.05 | 每次动作变化惩罚 |
| `terminal.r_goal` | 50 | 到达目标航点一次性奖励 |
| `PPOTrainer.reward_scale` | 0.02 | 训练时奖励缩放（价值目标量级为 O(1)） |
| `max_episode_time` | 1200 s | Episode 截断上限 |
| `task_timeout` | 900 s | 单 Agent 截断上限 |
| `los_tolerance` | 3 s | 失去间隔持续容忍时间 |

---

## 6. 测试设计要点

| 组件 | 必测用例 |
| --- | --- |
| `SimClock` | 整数倍约束（通过/拒绝）；`sim_time` 等式断言 |
| `AgentManager` | `reset` 时 `entry_time <= 0` 立即激活；进入→激活时机（本步末尾激活、返回值含初始观测/零奖励/未终止）；termination 四类与 truncation；终止优先；`possible_agents` 不变；同一 episode 内不同进入/离开时间 |
| `CpaCalculator` | `vv≈0`、TCPA<0、两机重合、正常交叉；输出无 inf/nan；`in_window` 使用物理量判定 |
| `KnnObservationBuilder` | 排除自身、非活动飞机与范围外飞机；形状与空间一致；邻机不足时填充与 mask 正确；值域在 [-1,1] |
| `DeltaActionTranslator` | 越界裁剪与 clipped 标记；掩码在 `target_spd`/`alt` 边界处正确；`action_mask` 为三元组 `int8` 且可被 `MultiDiscrete.sample(mask=...)` 接受；`step` 返回的掩码基于 `S_next`；指令下发后状态按预期变化 |
| `WeightedRewardSystem` | 分项之和等于 individual 奖励；λ=0/1 退化正确；ProgressTerm 的势函数差分；ManeuverTerm 依据 actions 判定变化；碰撞惩罚仅计一次；新激活 Agent 奖励为 0 |
| `RuleTerminationManager` | 每种原因一个用例；termination 与 truncation 互斥；`task_timeout` 依赖 `activated_at`；episode 结束时补齐截断 |
| `SafetyMonitor` | 人为构造冲突场景下 LoS/碰撞计数正确；仅统计 active 飞机；与奖励无关 |
| `ScenarioRegistry` | 同 seed 两次生成逐位一致；不同 seed 有差异；fingerprint 覆盖规格与生成航班且稳定；校验规则拒绝非法配置 |
| `BlueSkyParallelEnv` | 官方 `parallel_api_test`（严格模式 + 槽位模式）；返回字典键集合 = acting ∪ activated；`env.agents` 与返回键集合关系正确；`metadata` 存在；空间对象同一性；`state()` 形状稳定 |

---

## 7. 需求追踪（详细设计层）

| 需求组 | 设计类 | 测试 |
| --- | --- | --- |
| FR-001~009 引擎集成 | `BlueSkyAdapter`、`EngineLifecycle`、`UnitConverter`、`StateReader`、`AircraftSpec` | 集成测试 + 契约测试 |
| FR-010~018 Agent 管理 | `AgentManager`、`AgentRecord` | 生命周期测试 |
| FR-019~029 同步仿真 | `BlueSkyParallelEnv`、`SimClock`、`EventBus` | 时序测试 + `parallel_api_test` |
| FR-030~038 观察 | `ObservationBuilder` 及实现、`CpaCalculator`、`NeighborSelector` | 属性测试 |
| FR-040~046 动作 | `ActionTranslator` 及实现、`ActionMaskBuilder` | 单元 + 集成测试 |
| FR-047~055 奖励 | `RewardSystem` 及 5 个 `RewardTerm` | 分项一致性测试 |
| FR-056~063 终止 | `TerminationManager`、`TerminationReason` | 每原因一用例 |
| FR-064~073 场景 | `ScenarioSpec`、`ScenarioRegistry`、3 个生成器 | 种子复现测试 |
| FR-074~083 MARL | `PPOTrainer` / `IPPOTrainer` / `MAPPOTrainer`、`Policy` | 训练冒烟 + 评估一致性 |
| FR-084~094 评估 | `Evaluator`、`SafetyMonitor`、`MetricsAggregator`、`Exporter` | 指标正确性测试 |
| NFR-001~006 正确性 | `BlueSkyParallelEnv` | API 合规测试 |
| NFR 仿真一致性 | `BlueSkyAdapter` + 对照脚本 | 保真度实验 |
| NFR-007~012 可复现 | `Replayer`、`fingerprint`、`RunMeta` | 重放测试 |

---

## 8. 本阶段 UML 图清单

| 图 | 文件 | 内容 |
| --- | --- | --- |
| 20 | `20_design_class_core.puml` | 环境核心设计类 |
| 21 | `21_design_class_observations.puml` | 观测子系统设计类 |
| 22 | `22_design_class_actions.puml` | 动作子系统设计类 |
| 23 | `23_design_class_rewards.puml` | 奖励子系统设计类 |
| 24 | `24_design_class_agents_termination.puml` | 生命周期与终止设计类 |
| 25 | `25_design_class_adapter.puml` | 引擎适配层设计类 |
| 26 | `26_design_class_scenarios.puml` | 场景与配置设计类 |
| 27 | `27_design_class_recording_eval.puml` | 记录与评估设计类 |
| 28 | `28_design_class_marl_baselines.puml` | 训练与基线设计类 |
| 29 | `29_algorithm_step.puml` | step 算法流程 |
| 30 | `30_algorithm_observation.puml` | 观测构建与 CPA/TCPA 算法 |
| 31 | `31_algorithm_reward.puml` | 奖励计算算法 |
| 32 | `32_algorithm_lifecycle.puml` | 生命周期与终止判定算法 |
| 33 | `33_state_engine_adapter.puml` | 引擎适配层状态机 |

---

## 9. 阶段二（真实引擎实验流水线）UML 清单

**输入**：[阶段二计划](../../plans/2026-12-21-real-engine-validation-plan.md)（D11~D18）
**范围与状态**：本节图 34~45 对应建模阶段的设计产物（建模完成时各特性处于 `not_started`）；截至本轮文档回写（`docs-005`），训练基建、MARL 状态归一化、Tier B 基准、E7、E8-a/b/c、统计与报表均已落地并验证，当前精确状态以 `feature_list.json` 与下方 §9.1 为准。

| 图 | 文件 | 内容 |
| --- | --- | --- |
| 34 | `../01_requirements/34_use_case_experiment_operator.puml` | 实验操作者与评审者用例 |
| 35 | `../01_requirements/35_activity_real_engine_training.puml` | 真实引擎训练活动（分片、续训、隔离） |
| 36 | `../01_requirements/36_activity_statistical_report.puml` | 统计检验与报表活动 |
| 37 | `../01_requirements/37_state_run_lifecycle.puml` | run 生命周期状态机 |
| 38 | `../01_requirements/38_sequence_parallel_rollout.puml` | 轨迹级并行采样时序 |
| 39 | `../02_architecture/39_component_experiment_pipeline.puml` | 实验流水线组件图 |
| 40 | `../02_architecture/40_deployment_experiment_host.puml` | 实验主机部署图（多核采样 + GPU 更新） |
| 41 | `41_design_class_experiment_runner.puml` | 协议、编排、续训设计类 |
| 42 | `42_design_class_parallel_sampler.puml` | 轨迹级采样器设计类（含与旧接口差异） |
| 43 | `43_design_class_stats_report.puml` | 统计与报表设计类 |
| 44 | `44_algorithm_checkpoint_resume.puml` | 断点续训算法 |
| 45 | `45_algorithm_mappo_state_norm.puml` | MAPPO 状态归一化算法 |

**阶段二对既有设计的两处约束（实现时不得违反）：**

1. **采样契约**：`ParallelRolloutSampler` 现有 worker 只回传 episode 摘要且动作为 `argmax`，不能用于 PPO 训练；轨迹级采样必须回传 `obs_own / obs_neighbors / obs_neighbor_mask / state / actions / logp / values / rewards / terminations / truncations / valid` 与末尾 `V(s_next)`，并使用随机采样（见 D12、图 42）。
2. **状态维度**：`env.state()` 维度为 `1 + 13N`，`N` 由构造时的 `n_aircraft` 决定且 `reset()` 不改变；密度泛化会改变 MAPPO 集中式 Critic 的输入维度，主表只报 IPPO / Rule / Random，MAPPO 单列并标注 `state_dim_mismatch`（见 D18、图 45）。

### 9.1 阶段二实现落地对照（docs-005 最终回写）

本节记录阶段二建模约束在代码中的真实落点、验证证据与对计划的显式偏差。实验数字以 `results/` 与 `results/tables/` 为准，运行结论见 `docs/experiment_log.md`，决策修订见 `docs/decisions.md`。

| 建模对象 | 决策 / 图 | 实现落点 | 已验证状态与偏差说明 |
| --- | --- | --- | --- |
| 声明式实验协议 | D15、图 41 | `src/bluesky_pettingzoo/config/protocol.py`；`experiments/protocols/*.yaml`；`experiments/run_protocol.py` | 已落地。协议内容 sha256（与 YAML 排版无关）、未知字段拒绝、训练/评估种子隔离、`formal ⇒ engine=bluesky`、`n_aircraft ≤ id_pool_capacity` 均校验；`ScenarioEntry.overrides` 支持声明 `reward.lambda` 与 `simulation.decision_interval` 并计入协议哈希（供 exp-012 消融）。偏差：D11 计划原文“拒绝 fake 协议写入 `results/` 字符串路径”未按路径硬编码实现，改为 `formal` 布尔约束 + 独立 `out_root` 与文件名隔离（见下） |
| 单 run 生命周期与隔离 | D14、图 37、图 44 | `src/bluesky_pettingzoo/experiment/run_store.py`；`experiment/runner.py::execute_run` | 已落地。独立子进程 + 独立目录 6 核心文件、原子写、含 RNG 的 checkpoint、断点续训与重试。补充修复：`status==done` 但 `checkpoint.pt` 缺失时 `--resume` 不再直接跳过，而从 0 重训重建 checkpoint（解决跨机器回传丢失 `*.pt` 后无法评估的问题，单测 `test_done_run_with_missing_checkpoint_retrains` 覆盖） |
| run 级分片与并发 | D12、D23、图 35、图 39 | `experiment/runner.py::shard_runs` / `run_protocol` | 已落地。`--shard i/n`（1-based 取模切片）与 `--workers N` 多进程池为正式长跑唯一主路径；Tier B 36/36 done |
| 轨迹级采样契约（约束 1） | D12、图 38、图 42 | `src/bluesky_pettingzoo/marl/trajectory_sampler.py`；`marl/ppo.py`（`sampler_workers>1` 时走 `collect_parallel`） | 已落地并验证。worker 随机采样（非 argmax）并回传 `obs_own / obs_neighbors / obs_neighbor_mask / state / actions / logp / values / rewards / terminations / truncations / valid` 与末尾 `V(s_next)`，chunk 末尾强制 truncation 以统一 GAE。偏差：协议 `sampler_workers` 默认 1，正式 Tier B/E7/E8-c/exp-012 均未启用轨迹级采样（多进程采样实测加速比为负，见 `rollout_sampler_bench_real.json`）；旧 `ParallelRolloutSampler`（`wrappers/multiprocess.py`，argmax 摘要）已在 docstring 明确标注“仅评估/诊断用，不可用于 PPO 训练” |
| 长跑资源守护 | D20、D25、图 37、图 40 | `src/bluesky_pettingzoo/experiment/guard.py`；`marl/guards.py` | 已落地。步数/墙钟/RSS 守护与数值熔断、日志轮转、现场保留；`MAX_GRAD_NORM_BEFORE_CLIP` 阈值经 Tier B 实测尖峰证据由 100 修订为 `1e4`（见 `docs/decisions.md` D20） |
| 设备与评估一致性 | D13、D22 | `runner.ensure_device_available`；`PPOTrainer.evaluate(engine=...)` | 已落地。更新在 `--device`、环境采样与引擎评估在 CPU；评估从最终 checkpoint 重载参数并用确定性 argmax。偏差：本机纯 CPU 无 CUDA，GPU 更新耗时对比与 CUDA 跨设备一致性未实测（`skipped_devices=[cuda]` 如实记录），`--device cpu` 为本仓库默认 |
| MAPPO 状态归一化 | D17、D21、图 45 | `src/bluesky_pettingzoo/marl/norm.py`；`PPOTrainer._critic_state_tensor` | 代码落地：`RunningMeanStd` 训练更新/评估冻结、checkpoint 持久化、输出裁剪 `[-10,10]`。偏差：Tier B 主协议按与 v0.1.0 超参一致的口径使用未归一化 `mappo`；`mappo_norm` 仅有 fake 引擎小预算 A/B 证据，未纳入 Tier B 真实引擎正式对照（显式遗留，不声称已在真实引擎验证其有效性） |
| 统计与报表 | D16、图 36、图 43 | `experiments/stats.py`；`report.py`；`check_results.py`；`results/tables/` | 已落地并收紧。`eval.json` 已通过重评估回填 `per_seed` 字段；但为遵守“禁止把 3×10=30 个 episode 当独立样本”，显著性推断采用**两级聚合后在训练种子 stage1 均值上配对**（`pairing_unit="train_seed"`、`n_pairs=3`），bootstrap CI 固定种子可复现，Wilcoxon + Holm 校正 + Cliff's delta / Cohen's dz + 方向 `favors` 全部输出，不显著 126 组照报。计划 D16 原文“按评估种子配对 Wilcoxon（n=10~30）”与其“禁止伪重复”原则冲突，最终按训练种子配对，代价是 n=3 双侧最小 `p_raw=0.25`，功效限制在 `power_note` 与论文 Threats to Validity 声明 |
| 报表图表与论文数字同源 | stats-002/003/004、R18 | `experiments/report.py`、`e6_figures.py`、`latex_macros.py`、`check_paper_numbers.py`、`scripts/build_paper.py` | 已落地。报表前强制执行协议/结果门禁；必需图严格重生成（未刷新/缺失即报错）并 SHA256 同步到 `paper/cas-dc/figures`；PNG 去除时间戳元数据逐字节可复现；生成 `e4_real_macros.tex`/`numbers.tex` 宏注入正文，`mise run stats:verify` 全链路重算比对，`paper:build` 内置门禁且要求 `missing_chars=0` |
| 保真度与 sim-to-real | D11、E8 | `experiments/e8_fidelity.py`；`experiments/e8c_sim2real.py` | E8-a/b 已完成（crossing 位置 RMSE 约 `1e-9` m，merging/parallel 转弯插值偏差最大约 17.46 m，终止一致率 1.0）；E8-c 已完成 18/18 组真实引擎评估（绝对差/相对差 + run 级与组级 bootstrap CI，CSV 导出，结论写入 `docs/experiment_log.md` §16）。口径偏差：A 组原 Windows `checkpoint.pt` 未归档，本地 Linux CPU 按同一 `e8c_fake.yaml` 协议与种子重建 checkpoint，因 BLAS/线程浮点差异训练轨迹非逐位一致，E8-c 数字为本地自洽 A/B 口径 |
| 泛化实验与状态维度规则（约束 2） | D18、图 45 | `core/parallel_env.py::state`；`experiments/e7_generalization.py`；`scenarios/generator.py`（`jitter_scale`） | 已落地并验证。`env.state()` 为 `1 + N(active) + 12N(特征) = 1+13N`（`N=len(possible_agents)`，构造时固定，`reset()` 不改 N）。E7 四维度（未见种子 `10..19`、密度 `{2,4,6,8,12}`、间隔 `{1,5,10}s`、几何扰动 `jitter_scale∈{2,3}`）已跑完并输出 CSV/JSON/热力图。两处与计划原文的有意偏差/裁剪：① MAPPO 密度泛化**不做 padding/截断**，因为评估只用 Actor 确定性 argmax（Actor 观测维度 `own13 + K*11` 不随 N 变化），不经过集中式 Critic，直接评估不改变网络输入分布，`handling` 字段明确说明原因并标注 `state_dim_mismatch`；② 邻机数 K 维度泛化按 `exp-007` notes 许可**显式裁剪**（改变 K 会改变 Actor 观测维度 `13+11K` 本身，超出纯推理泛化范围，需重训对应 K 模型）；③ 几何扰动通过新增可选 `jitter_scale` 实现（统一缩放进入时刻/速度/高度/航路旋转随机化幅度），默认 `1.0` 保持场景指纹 `60dd248224347abe` 逐位不变（`exp:determinism` 验证）；④ 跨决策间隔回报绝对值不可直接比较，36 行均带 `CROSS_INTERVAL_NOTE` |
| 真实引擎消融复现 | exp-012（计划外补充实验） | `experiments/e12_ablation.py`；`experiments/protocols/exp012_*.yaml` | 按正式预算（crossing/dense 16384、merging 32768 步）与 3 训练种子执行，λ∈{0, 0.5, 1} 与 dt∈{1, 5, 10} s **两维度独立扫描**（非全交叉，参考点 λ=0/dt=5 复用 Tier B 与 E8-c fake 基线，避免重复训练）；real（bluesky）与 fake（FakeEngine）双口径对照，报告含两级聚合、配对差值 CI 与跨口径差异解释（执行状态以 `feature_list.json` 为准） |

**显式裁剪与偏差汇总（不静默省略）**：

1. 邻机数 K 泛化维度裁剪（理由：改变 Actor 观测维度本身，需独立重训而非冻结策略泛化；`exp-007` notes 允许）。
2. MAPPO 密度泛化不做 Critic 输入 padding/截断，改为纯 Actor 前向评估并单列标注 `state_dim_mismatch`（计划 D18 建议 padding/截断，实现论证其非必要且会扭曲 Critic 分布）。
3. D17 `mappo_norm` 未纳入 Tier B 真实引擎正式基准（保持与 v0.1.0 超参可比），仅有 fake 小预算 A/B。
4. D11 未按字符串路径禁止 fake 写入 `results/` 目录，而以 `formal=true ⇒ engine=bluesky` + 独立 `out_root`（如 `results/exp012_fake/`）与独立文件名隔离正式与对照结果；冒烟输出到被 gitignore 的 `results/smoke/`。
5. D12 轨迹级多进程采样契约已实现并有单测，但正式训练默认 `sampler_workers=1`（多进程采样实测加速比 <1），正式加速手段为 run 级并发（D23）。
6. D13 GPU 更新对比与 CUDA 跨设备一致性未实测（本机 CPU-only），仅 CPU 实测，`--device cpu` 默认。
7. 统计推断 n=3 训练种子下 Wilcoxon 双侧 `p_raw≥0.25`、Holm 后无 `p<0.05` 显著项，结论依赖效应量与 CI 方向而非显著性声明。
8. 跨机器/跨线程数 RL 训练不保证逐位一致（D19 仅覆盖引擎状态推进、动作序列与重放确定性）；`done` 但缺 `checkpoint.pt` 时本地重训补齐，与原丢失 checkpoint 的差异已在 E8-c 显式披露。

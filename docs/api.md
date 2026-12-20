# API Reference（核心接口）

## 1. 环境：`BlueSkyParallelEnv`

```python
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv

env = BlueSkyParallelEnv(
    config=None,              # EnvConfig | dict | None
    engine="fake",            # "fake" | "bluesky" | EngineAdapter 实例
    scenario=None,            # 场景名，默认取 config.scenario.name
    recorder=None,            # MetricsSink（如 Recorder）
    scenario_provider=None,   # ScenarioRegistry 或自定义 ScenarioProvider
)
```

### 关键属性

| 属性 | 说明 |
| --- | --- |
| `possible_agents` | 固定 ID 池（`AC000`…），环境生命周期内不变 |
| `agents` | 当前活动 Agent 列表，每步更新 |
| `observation_spaces` / `action_spaces` | 按 Agent 缓存的 Space，`observation_space(a)` 多次调用返回同一对象 |
| `metadata` | `{"name", "render_modes", "is_parallelizable": True}` |
| `scenario_fingerprint` | 当前场景指纹（覆盖规格与生成航班） |
| `sim_time` / `step_count` | 仿真时间与决策步数，恒满足 `sim_time = step_count × decision_interval` |

### 方法

- `reset(seed=None, options=None) -> (obs, infos)`
  - `seed` 决定场景生成；`options` 支持 `{"scenario", "density", "difficulty"}`，未识别键忽略。
  - 返回初始活动 Agent 的观测与 `infos`，`infos[agent]["action_mask"]` 基于初始快照 `S_0`。
- `step(actions) -> (obs, rewards, terminations, truncations, infos)`
  - 校验 `set(actions) == set(env.agents)`，动作必须属于 `action_space`，否则抛 `ValueError`。
  - 返回键集合 = 本步行动 Agent（含本步终止者）∪ 本步新激活 Agent。
  - 新激活 Agent：初始观测、奖励 `0.0`、`termination=False`、`truncation=False`、`newly_activated=True`；下一步开始提交动作。
  - 终止 Agent：在本步返回字典中 `termination/truncation=True`，随后从 `env.agents` 移除。
  - 本步返回的 `action_mask` 基于 `S_next`；本步动作裁剪使用 `mask(S_t)`。
  - `env.agents` 为空时调用 `step` 抛 `RuntimeError`（应先 `reset`）。
- `state() -> np.ndarray`：全局状态（CTDE），形状 `1 + 13N`。
- `last_snapshot() -> StateSnapshot`：最近一次状态快照。
- `observation_space(agent)` / `action_space(agent)` / `render()` / `close()`。

### 观测空间

`gymnasium.spaces.Dict`：

| 键 | 形状 | 含义 |
| --- | --- | --- |
| `own` | `Box(-1,1,(13,),float32)` | 位置 x/y、高度、速度、航向 sin/cos、垂直速度、到下一航点距离、航向误差、目标航向误差、速度误差、高度误差、任务进度 |
| `neighbors` | `Box(-1,1,(K,11),float32)` | Δx、Δy、Δz、Δvx、Δvy、Δvz、相对航向 sin/cos、CPA、TCPA、冲突窗口指示 |
| `neighbor_mask` | `MultiBinary(K)` | 1 表示真实有效邻机 |

### 动作空间

`MultiDiscrete([5, 3, 3])`：航向（大幅左/小幅左/保持/小幅右/大幅右）、速度（减/保持/加）、垂直（降/保持/升）。保持索引 `(2, 1, 1)`。

`infos[agent]["action_mask"]` 为 `(int8[5], int8[3], int8[3])` 三元组，1=允许、0=屏蔽，可直接传入 `MultiDiscrete.sample(mask=...)`。

### infos 字段

| 键 | 说明 |
| --- | --- |
| `action_mask` | 基于 `S_next` 的下一步动作掩码 |
| `reward_terms` | 各奖励分项（新激活 Agent 全 0） |
| `termination_reason` | `COMPLETED` / `LEFT_AIRSPACE` / `COLLISION` / `LOSS_OF_SEPARATION` / `TIMEOUT` / `None` |
| `action_clipped` | 本步三个维度是否被裁剪 |
| `newly_activated` | 是否为本步新激活 |

## 2. 槽位模式：`SlotModeWrapper`

```python
from bluesky_pettingzoo.wrappers.slot_mode import SlotModeWrapper
env = SlotModeWrapper(BlueSkyParallelEnv(engine="fake"))
```

- `agents` 恒等于 `possible_agents`；未激活/已终止槽位返回全零观测、全 0 掩码、奖励 0，动作被忽略。
- 终止/截断不通过 `terminations/truncations` 暴露（保持 Parallel API 合规），底层 episode 结束信号折叠到 `infos[agent]["episode_done"]`；底层 episode 结束后下一次 `step` 自动重开一局。

## 3. 配置

```python
from bluesky_pettingzoo.config.config import EnvConfig, ConfigSchema, load_config
cfg = load_config("config.yaml", overrides={"simulation": {"decision_interval": 5.0}})
```

配置节：`simulation`、`airspace`、`observation`、`action`、`reward`、`termination`、`scenario`。全部数值使用 SI 单位（m、m/s、s、度）。默认值见 `config/config.py::DEFAULT_CONFIG`。

## 4. 核心数据类型（`core.types`）

- `StateSnapshot`：SoA 数组，字段包括 `sim_time, ids, x, y, alt, gs, hdg, vs, active, target_hdg, target_spd, target_alt, target_vs, wp_x, wp_y, wp_alt, dist_to_goal, progress, planned_elapsed, xtrack_error`；方法 `index_of`、`indices_of`、`subset`。
- `ActionMask`：`mask_hdg[N,5]`、`mask_spd[N,3]`、`mask_vs[N,3]`（`int8`）；`for_agent(i)` 返回三元组。
- `ActionBatch` / `CommandBatch` / `Event` 体系 / `EpisodeRecord` / `RunMeta` / `EngineConfig`。
- 协议：`EngineAdapter`、`ScenarioProvider`、`EventSubscriber`、`MetricsSink`。

## 5. 引擎适配层

```python
from bluesky_pettingzoo.bluesky_adapter.adapter import BlueSkyAdapter
from bluesky_pettingzoo.core.types import EngineConfig
adapter = BlueSkyAdapter(config=EngineConfig(), dt_sim=0.1)
adapter.reset(seed=0)
```

- 同一进程只允许一个活动 `BlueSkyAdapter` 实例，第二个实例 `reset` 抛 `RuntimeError`；`close()` 释放。
- `FakeEngine` 为纯 numpy 运动学实现，与真实适配器共用契约测试。
- `UnitConverter` 是唯一单位换算点。

## 6. 场景

```python
from bluesky_pettingzoo.scenarios.registry import ScenarioRegistry
reg = ScenarioRegistry()
inst = reg.build("crossing", seed=0, n_aircraft=4, density="medium", difficulty="easy")
inst.flights, inst.fingerprint
```

- 预置场景：`crossing`、`merging`、`dense`。
- `ScenarioSpec.to_yaml(path)` / `ScenarioSpec.from_yaml(path)`。

## 7. 记录、评估与基线

```python
from bluesky_pettingzoo.recording.recorder import Recorder
from bluesky_pettingzoo.evaluation.evaluator import Evaluator
from bluesky_pettingzoo.baselines.rule_based import RuleBasedPolicy

rec = Recorder(enabled=True, out_dir="results/recordings")
env = BlueSkyParallelEnv(engine="fake", recorder=rec)
ev = Evaluator(config=env.config, engine="fake", seeds=[0, 1, 2])
records = ev.run(env=env, policy=RuleBasedPolicy())
agg = ev.aggregate(records)
```

## 8. MARL

```python
from bluesky_pettingzoo.marl.ippo import IPPOTrainer
from bluesky_pettingzoo.marl.mappo import MAPPOTrainer
from bluesky_pettingzoo.marl.ppo import run_training

trainer = MAPPOTrainer(
    env=env, hidden=[64, 64], epochs=10, minibatch_size=64, lr=2e-3, reward_scale=0.02,
)
hist = run_training(trainer, total_steps=16384, rollout_steps=1024, seed=1000)
trainer.save("results/ckpt.pt")
res = trainer.evaluate(seeds=[0, 1, 2])
```

- `IPPOTrainer.critic_input = "local_obs"`（局部价值头）；`MAPPOTrainer.critic_input = "global_state"`（集中式 Critic 使用 `env.state()`）。
- `RolloutBuffer.compute_gae`：`termination` 不 bootstrap 且优势不跨 termination 传播；`truncation` 用 `V(s_next)` bootstrap 后截断传播；`valid=False` 槽位不参与。
- `PPOTrainer.reward_scale`（默认 0.02）：训练时奖励缩放，使价值目标量级为 O(1)；`evaluate` 报告的仍是未缩放的环境奖励。
- `run_training`：每次 rollout 场景种子递增（`seed + rollout_idx`），避免过拟合单一几何构型。

# 场景文档

## 1. 场景模型

- `ScenarioSpec`：`name`、`seed`、`n_aircraft`、`density`、`difficulty`、`bounds`、`flights`、`randomize`。
- `FlightPlanSpec`：`flight_id`、`entry_time`、`cruise_speed`、`cruise_alt`、`waypoints`（至少 2 个航点）。
- `Waypoint`：`lat`、`lon`、`alt`、`speed`。
- `ScenarioInstance`：解析后的 `spec`、`flights` 与 `fingerprint`。

## 2. 预置场景

| 名称 | 默认飞机数 | 特征 | 进入策略 |
| --- | --- | --- | --- |
| `crossing` | 4 | 多架飞机从不同方向穿越中心区域，同高度同速度以构造冲突 | 全部 `entry_time = 0` |
| `merging` | 4 | 从西侧不同方向汇入同一航路点 `(0,0)`，再沿共同航路向东飞行 | 间隔 10 s（easy）/ 8 s（medium）/ 6 s（hard） |
| `dense` | 10 | 随机弦向航路穿越中心附近，高度分层 9000~10600 m，动态进入 | 间隔 `2 × decision_interval` |

局部坐标：以空域中心 `(ref_lat, ref_lon)` 为原点，x 向东、y 向北，单位 m；航路半径 20 km。

## 3. 配置与覆盖

```python
from bluesky_pettingzoo.scenarios.registry import ScenarioRegistry
reg = ScenarioRegistry()
inst = reg.build(
    "crossing", seed=42,
    n_aircraft=6, density="high", difficulty="hard",
)
```

YAML 保存/加载：

```python
inst.spec.to_yaml("results/crossing.yaml")
from bluesky_pettingzoo.scenarios.spec import ScenarioSpec
spec = ScenarioSpec.from_yaml("results/crossing.yaml")
```

## 4. 校验规则（`ScenarioGenerator.validate`）

1. `n_aircraft == len(flights)` 且不超过 ID 池容量。
2. 至少一个航班 `entry_time = 0`（首个进入为 0）。
3. 全部 `entry_time >= 0`、`< max_episode_time`、且为 `dt_sim` 整数倍。
4. 每个航班至少 2 个航点，`cruise_speed > 0`，航点与巡航高度位于空域范围内。
5. 预计结束时间 `entry_time + route_length / cruise_speed <= max_episode_time`。
6. **连续活动保证**：任意决策时刻至少有一个航班在空域内（不存在无活动 Agent 的空窗）。

## 5. 随机性与指纹

- 生成器使用 `numpy.random.default_rng(spec.seed)`；抖动项：航路绕空域中心小角度旋转（±2°）、速度（±2%）、高度（±10 m）、进入时间（±0.4 s 后量化到 `dt_sim`；`entry_time = 0` 的航班不抖动）。
- 指纹：`sha256(canonical_json(规格字段 + 生成航班))[:16]`，相同规格必然得到相同指纹与相同初始场景；生成器行为变化会导致指纹变化。

## 6. 添加新场景

1. 继承 `ScenarioGenerator`，实现 `default_spec(seed, **overrides) -> ScenarioSpec`。
2. 在 `ScenarioRegistry` 中 `register(name, generator)`。
3. 通过 `validate` 与种子复现测试。

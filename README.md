# BlueSky-PettingZoo

基于 [BlueSky](https://github.com/OpenATMorg/BlueSky) 的**飞机中心化**多智能体空中交通仿真平台，符合 PettingZoo Parallel API。每架活动飞机映射为一个独立 Agent，支持动态进入/离开、多速率同步决策、可配置观测/动作/奖励/终止，以及 IPPO/MAPPO 基线训练与可复现实验。

## 特性

- **引擎适配层**：全项目唯一 `import bluesky` 的包；`BlueSkyAdapter` 单进程单实例，`FakeEngine` 纯 numpy 运动学实现供离线测试。
- **PettingZoo Parallel API**：严格模式（`agents` 动态增减）与槽位模式（`SlotModeWrapper`，`agents` 恒等于 `possible_agents`）均通过官方 `parallel_api_test`。
- **固定维度观测**：`own` 13 维 + `K` 邻机 11 维 + `neighbor_mask`；排除自身/非活动/超范围邻机。
- **增量动作**：`MultiDiscrete([5,3,3])`；`action_mask` 为按维度 `int8` 三元组，可直接传入 `MultiDiscrete.sample(mask=...)`。
- **可解释奖励**：Safety / Efficiency / Progress / Maneuver / Terminal 五项，支持 individual / shared / 混合。
- **场景套件**：Crossing / Merging / Dense，YAML 配置 + 种子复现 + 场景指纹。
- **记录与评估**：Recorder（JSONL + NPZ，默认关闭）、Replayer 确定性重放、SafetyMonitor 独立安全判定、CSV/JSON 导出与 `run_meta.json`。
- **MARL**：自研轻量 IPPO / MAPPO（参数共享 Actor，MAPPO 集中式 Critic），RolloutBuffer 区分 termination/truncation 与 valid 掩码。
- **实验脚本**：E1 合规、E2 保真度、E3 性能、E4 基准、E5 消融、E6 出图。

## 安装

依赖由 `mise` 统一调度，内部使用 `uv` 解析与锁定（`uv.lock`）：

```bash
mise run init        # 安装依赖 + 运行基础验证
mise run verify      # lint + typecheck + 单元测试 + API 合规
```

或直接使用 uv：

```bash
uv sync --extra dev
uv run pytest tests/unit tests/api -q
```

## Quick Start

```python
import numpy as np
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.baselines.rule_based import RuleBasedPolicy

env = BlueSkyParallelEnv(
    engine="fake",              # 真实引擎用 "bluesky"
    config={"scenario": {"name": "crossing", "n_aircraft": 4, "seed": 0}},
)
policy = RuleBasedPolicy()
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {a: policy.act(obs[a], infos[a]["action_mask"]) for a in env.agents}
    obs, rewards, terminations, truncations, infos = env.step(actions)
print("sim_time:", env.sim_time, "fingerprint:", env.scenario_fingerprint)
env.close()
```

## 常用命令

| 命令 | 作用 |
| --- | --- |
| `mise run install` | `uv sync --extra dev --extra train --extra plot`（CPU-only torch） |
| `mise run verify` | ruff + mypy + unit + api |
| `mise run test:integration` | 真实 BlueSky 集成测试 |
| `mise run spike:headless` | BlueSky 无界面 API 探针 |
| `uv run python experiments/e1_api.py` | E1 API 合规 |
| `uv run python experiments/e2_fidelity.py` | E2 保真度对照 |
| `uv run python experiments/e3_perf.py` | E3 性能与扩展性 |
| `uv run python experiments/e4_marl.py` | E4 MARL 基准（`--full` 完整模式） |
| `uv run python experiments/e5_ablation.py` | E5 消融 |
| `uv run python experiments/e6_figures.py` | 由结果文件生成图表 |
| `mise run exp:smoke` | FakeEngine 端到端协议冒烟（含续训与评估） |
| `mise run exp:determinism` | 真实 BlueSky 确定性与重放核验 |
| `mise run exp:real` / `exp:validate` | Tier B 真实引擎基准（36 runs）/ 协议完整性门禁 |
| `mise run exp:e7` / `exp:e8c` / `exp:exp012` | 泛化 / sim-to-real 迁移 / 两维消融正式实验 |
| `mise run exp:report` / `stats:verify` | 统计表与严格图表生成同步 / 论文数字全链路一致性校验 |
| `mise run paper:deps` / `paper:build` | 无 root 安装用户态 TinyTeX / 构建 PDF（强制 `missing_chars=0`） |

> 完整训练、分片续训、评估、产物与结果回传说明见 **`docs/experiment_runbook.md`**；新机器复现边界见 **`docs/reproducibility.md`**。

## 目录结构

```
src/bluesky_pettingzoo/
  config/            # EnvConfig / ConfigSchema / ComponentRegistry
  core/              # types / clock / events / geo / parallel_env
  agents/            # AgentManager / AgentRecord
  bluesky_adapter/   # BlueSkyAdapter / FakeEngine / RouteTracker / UnitConverter
  observations/      # CpaCalculator / NeighborSelector / KnnObservationBuilder
  actions/           # PerformanceLimits / ActionMaskBuilder / DeltaActionTranslator
  rewards/           # 五个 RewardTerm + WeightedRewardSystem
  termination/       # RuleTerminationManager
  scenarios/         # ScenarioSpec / ScenarioGenerator / Crossing / Merging / Dense
  wrappers/          # SlotModeWrapper / StatsWrapper
  recording/         # Recorder / Replayer
  evaluation/        # SafetyMonitor / Evaluator / MetricsAggregator / Exporter / run_meta
  baselines/         # Policy / RandomPolicy / RuleBasedPolicy
  marl/              # ActorNetwork / CentralizedCritic / RolloutBuffer / IPPO / MAPPO
tests/{unit,api,integration}
experiments/         # e1~e6
scripts/             # spike_headless / spike_isolation / vanilla_bluesky_reference
docs/                # 需求、计划、建模、决策、API、场景、复现指南
paper/               # 论文稿件
```

## 文档

- 需求：[Communication.md](Communication.md)
- 实施计划：[docs/plans/2026-12-20-bluesky-pettingzoo-plan.md](docs/plans/2026-12-20-bluesky-pettingzoo-plan.md)
- 建模与详细设计：[docs/modeling/](docs/modeling/)
- 决策记录：[docs/decisions.md](docs/decisions.md)
- API / 场景 / 复现：[docs/api.md](docs/api.md)、[docs/scenarios.md](docs/scenarios.md)、[docs/reproducibility.md](docs/reproducibility.md)
- 实验日志：[docs/experiment_log.md](docs/experiment_log.md)

## 发布与归档

- 发布清单与复现步骤：[docs/release_checklist.md](docs/release_checklist.md)
- v0.2.0 Zenodo DOI：[10.5281/zenodo.25591841](https://doi.org/10.5281/zenodo.25591841)
- Zenodo DOI：[10.5281/zenodo.25473685](https://doi.org/10.5281/zenodo.25473685)
- v0.2.0 发布说明：[docs/release_notes_v0.2.0.md](docs/release_notes_v0.2.0.md)；v0.1.0 发布说明：[docs/release_notes_v0.1.0.md](docs/release_notes_v0.1.0.md)
- Zenodo 元数据：`.zenodo.json`；引用信息：`CITATION.bib`
- 生成归档包：`mise run release:archive`（输出 `dist/bluesky-pettingzoo-0.2.0.tar.gz`）
- 论文 PDF：`mise run paper:build`（输出 `paper/cas-dc/main.pdf`，需 XeLaTeX + cas-dc/ctex）
- 发布到 GitHub：`mise run release:github`；归档到 Zenodo：`ZENODO_TOKEN=... mise run release:zenodo`

## 许可证

GPL-3.0-or-later，见 [LICENSE](LICENSE)。BlueSky 本身为 GPL-3.0，本平台直接 `import bluesky`，分发时需保持许可证兼容。

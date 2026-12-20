# 进度日志

> 通用仓库内会话进度日志；开工前读取，交接前更新。

## 当前已验证状态

- 仓库根目录：`C:/Users/Chris/Code/Bluesky-PettingZoo`
- 标准启动路径：`mise run init`
- 标准验证路径：`mise run verify`（ruff + mypy + 61 项 unit/api 测试通过）
- 完整测试：`uv run pytest tests -q`（含真实 BlueSky 集成测试，共 69 项通过）
- 当前最高优先级未完成功能：`marl-004`（IPPO/MAPPO 收敛验证，in_progress）
- 当前 blocker：无硬阻塞；完整 E4/E5 正式实验需要较长训练时间（`--full` 模式）

## 已完成模块

- 基础设施：GPL-3.0 LICENSE、pyproject/uv.lock、mise.toml、CI、边界守卫测试
- 引擎适配层：BlueSkyAdapter / FakeEngine / RouteTracker / UnitConverter / StateMachine
- 环境核心：BlueSkyParallelEnv / SimClock / EventBus / AgentManager / SlotModeWrapper / StatsWrapper
- 语义组件：KnnObservationBuilder / CpaCalculator / DeltaActionTranslator / ActionMaskBuilder / 5 个 RewardTerm / RuleTerminationManager
- 场景：ScenarioSpec / YAML / 校验 / 指纹 / Crossing / Merging / Dense
- 记录与评估：Recorder / Replayer / SafetyMonitor / Evaluator / MetricsAggregator / Exporter / run_meta
- 基线：RandomPolicy / RuleBasedPolicy；MARL：ActorNetwork / CentralizedCritic / RolloutBuffer / IPPO / MAPPO / ParallelRolloutSampler
- 实验脚本：e1_api / e2_fidelity / e3_perf / e4_marl / e5_ablation / e6_figures（结果与图表已落盘）
- 文档与论文：README、docs/api.md、docs/scenarios.md、docs/architecture.md、docs/reproducibility.md、docs/experiment_log.md、docs/perf_baseline.md、docs/bluesky_api_notes.md、docs/decisions.md、paper/paper.md、CITATION.bib

## 会话记录

### Session 001

- 日期：2026-12-20
- 本轮目标：审查 modeling 并修复 UML/详细设计
- 已完成：32 张 PlantUML 语法与语义修复，全部通过 checkonly 与 SVG 渲染
- 运行过的验证：plantuml checkonly / tsvg（32/32）
- 已记录证据：docs/modeling 下各文件
- 提交记录：待提交
- 已知风险：无

### Session 002

- 日期：2026-12-20
- 本轮目标：按 feature_list 与 modeling 设计实现平台全部模块、实验、文档与论文初稿
- 已完成：56 项任务中 51 项 passing（见 feature_list.json）；wrapper-002 多进程采样已完成
- 运行过的验证：`mise run verify` 通过；`uv run pytest tests -q` 69 项通过；E1~E6 已运行
- 已记录证据：results/*.json、figures/*.png、feature_list.json evidence 字段
- 提交记录：见 git log
- 已知风险：E4/E5 仅快速模式；论文数字为快速模式结果，待 `--full` 正式运行替换
- 下一步最佳动作：运行 `uv run python experiments/e4_marl.py --full` 与 `e5_ablation.py` 完整模式，更新 paper/paper.md、docs/experiment_log.md 与 feature_list 状态

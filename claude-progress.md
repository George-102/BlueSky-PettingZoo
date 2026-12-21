# 进度日志

> 通用仓库内会话进度日志；开工前读取，交接前更新。

## 当前已验证状态

- 仓库根目录：`C:/Users/Chris/Code/Bluesky-PettingZoo`
- 标准启动路径：`mise run init`
- 标准验证路径：`mise run verify`（ruff + mypy + 66 项 unit/api 测试通过）
- 完整测试：`uv run pytest tests -q`（78 项通过，含真实 BlueSky 集成测试）
- 当前最高优先级未完成功能：无（56/56 passing）
- 当前 blocker：无；v0.1.0 已发布到 GitHub 并归档到 Zenodo（DOI 10.5281/zenodo.25473685），`mise run release:verify` 四项 PASS

## 已完成模块

- 基础设施：GPL-3.0 LICENSE、pyproject/uv.lock、mise.toml、CI、边界守卫测试、release:archive 任务
- 引擎适配层：BlueSkyAdapter / FakeEngine / RouteTracker / UnitConverter / StateMachine
- 环境核心：BlueSkyParallelEnv / SimClock / EventBus / AgentManager / SlotModeWrapper / StatsWrapper
- 语义组件：KnnObservationBuilder / CpaCalculator / DeltaActionTranslator / ActionMaskBuilder / 5 个 RewardTerm / RuleTerminationManager
- 场景：ScenarioSpec / YAML / 校验 / 指纹 / Crossing / Merging / Dense
- 记录与评估：Recorder / Replayer / SafetyMonitor / Evaluator / MetricsAggregator / Exporter / run_meta
- 基线：RandomPolicy / RuleBasedPolicy；MARL：ActorNetwork / CentralizedCritic / RolloutBuffer / IPPO / MAPPO / ParallelRolloutSampler
- 实验脚本：e1_api / e2_fidelity / e3_perf / e4_marl（支持 --scenarios/--methods/--merge-results）/ e5_ablation / e6_figures
- 文档与论文：README、docs/api.md、docs/scenarios.md、docs/architecture.md、docs/reproducibility.md、docs/experiment_log.md、docs/perf_baseline.md、docs/bluesky_api_notes.md、docs/decisions.md、docs/release_checklist.md、paper/paper.md、CITATION.bib、.zenodo.json

## 会话记录

### Session 001

- 日期：2026-12-20
- 本轮目标：审查 modeling 并修复 UML/详细设计
- 已完成：32 张 PlantUML 语法与语义修复，全部通过 checkonly 与 SVG 渲染
- 运行过的验证：plantuml checkonly / tsvg（32/32）
- 已记录证据：docs/modeling 下各文件
- 提交记录：见 git log
- 已知风险：无

### Session 002

- 日期：2026-12-20
- 本轮目标：按 feature_list 与 modeling 设计实现平台全部模块、实验、文档与论文初稿
- 已完成：平台核心、适配层、组件、场景、记录评估、基线、MARL、多进程采样、E1~E6、文档与论文
- 运行过的验证：`mise run verify`、`uv run pytest tests -q`
- 已知风险：E4/E5 快速模式结果未证明收敛

### Session 003

- 日期：2026-12-20
- 本轮目标：完成 `marl-004` 收敛验证与 `release-001` 本地发布准备
- 已完成：
  - 修复 `RolloutBuffer.compute_gae`：termination 截断优势反向传播（防止跨 episode 污染）
  - 奖励默认尺度重平衡（alpha 0.05、scale_delay 300、scale_xtrack 100000、d_max 20000）
  - `PPOTrainer.reward_scale`（默认 0.02）；`run_training` 每次 rollout 递增场景种子
  - E4 `--full` 重跑：IPPO 平均回报 181.61 / 150.62 / 372.65，完成率 0.99 / 0.89 / 0.93，均零碰撞且显著优于 Random；MAPPO 121.24 / 40.80 / 184.86，完成率 0.84 / 0.58 / 0.76
  - E5 重跑、E1/E2 复核、图表重生成；78 项测试通过
  - 发布准备：`.zenodo.json`、`docs/release_checklist.md`、`mise run release:archive`、本地标签 v0.1.0
- 运行过的验证：`uv run pytest tests -q`（78 项通过）、`ruff`、`mypy`、E1/E2/E4/E5/E6
- 已记录证据：results/e4_marl.json、results/e5_ablation.json、figures/*.png、feature_list.json
- 已知风险：MAPPO Merging/Dense 弱于 IPPO（集中式 Critic 输入未归一化）；release-001 外部步骤需远端与账号

### Session 004

- 日期：2026-12-21
- 本轮目标：完成论文 cas-dc LaTeX 排版与 release-001 本地准备
- 已完成：
  - 新增 `paper/cas-dc/main.tex` + `main.pdf`（7 页）：修复 `\times` 缺字形（改 `×`）、长代码断行、Table 1/3/4 溢出、附录独立页
  - `experiments/e6_figures.py` 优化：E4 按（场景，方法）聚合 5 种子、图例外置；E5 2×2 图放大
  - 新增 `scripts/build_paper.py` + `mise run paper:build`（同步图表、XeLaTeX 两遍、清理中间文件、报告 missing_chars）
  - 新增 `scripts/publish_github.py` / `scripts/zenodo_release.py` 与 `mise run release:github` / `release:zenodo`
  - 新增 `docs/release_notes_v0.1.0.md`；更新 README、reproducibility、release_checklist、feature_list
  - 分支改名为 `main`；标签 `v0.1.0` 指向最终提交；归档包 206 文件
- 验证：ruff 通过、mypy 62 文件通过、论文 missing_chars=0
- 已知风险：外部发布被工具层安全策略拦截，需用户终端执行两条发布命令

### Session 005

- 日期：2026-12-21
- 本轮目标：完成 release-001 外部发布与最终验证
- 已完成：用户在终端执行 `release:github` 与 `release:zenodo`；GitHub 仓库/Release/归档包与 Zenodo DOI 均已生成；`release:verify` 四项 PASS 并自动把 `release-001` 置为 `passing`（56/56）
- 运行过的验证：`mise run release:verify`（remote/tag_pushed/release/zenodo_doi 全 PASS）；Release 附件 sha256 与本地归档包一致；Zenodo 记录页确认 Published、Version 0.1.0
- 已记录证据：results/zenodo_release.json、docs/zenodo_doi.txt、CITATION.bib、README.md、docs/release_checklist.md
- 已知风险：无

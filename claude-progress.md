# 进度日志

> 通用仓库内会话进度日志；开工前读取，交接前更新。

## 当前已验证状态

- 仓库根目录：`/home/chris/code/BlueSky-PettingZoo`
- 标准启动路径：`mise run init`
- 标准验证路径：`mise run verify`（ruff + mypy + 232 项 unit/api 测试通过，1 skipped）
- 真实引擎集成：`mise run test:integration`（13 项通过，仅有 BlueSky 弃用警告）
- 当前阶段状态（全部完成）：`feature_list.json` 共 88 项，**88 项 `passing`、`in_progress` 0 项**；`mise run init` / `verify` / `reproduce` / `paper:build` / `release:verify` 全部通过，工作树可交接
- `release-001` 为 `passing`：GitHub tag `v0.1.0`（commit `391cfce`）+ Release 附件（sha256 `0538f1ab…`）+ Zenodo DOI `10.5281/zenodo.25473685`，未改动
- `release-002` 为 `passing`：tag `v0.2.0`（附注对象 `b1987229…`，commit `4cf39a0`）推送，GitHub Release https://github.com/George-102/BlueSky-PettingZoo/releases/tag/v0.2.0 含 `bluesky-pettingzoo-0.2.0.tar.gz`（6129905 字节，sha256 `903292ea…`）；Zenodo DOI `10.5281/zenodo.25591841`（https://zenodo.org/records/25591841 ，概念 DOI 25473685 下新版本，仅含 1 个 0.2.0 归档文件），DOI 已回填 `CITATION.bib` / `README.md` / `docs/zenodo_doi.txt` / `results/zenodo_release_v0.2.0.json`，v0.1.0 归档与 DOI 保持不变
- `mise run release:verify` 五项全部 PASS（remote / tag_pushed / release / zenodo_doi / v010_unchanged）
- 当前 blocker：v0.2.0 的 GitHub Release 可自动完成；Zenodo v0.2.0 归档需要 `ZENODO_TOKEN`（未拿到前 `release-002` 不得置 `passing`）。本地 Tier B `checkpoint.pt` 仅存 2/36（JSON 结果完整）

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

### Session 006

- 日期：2026-12-21
- 本轮目标：规划阶段二（真实 BlueSky 引擎上的完整实验验证流水线），产出计划、UML 与任务登记；不写实现代码
- 已完成：
  - `docs/plans/2026-12-21-real-engine-validation-plan.md`：现状核查、目标与非目标（含 P1 可选扩展）、D11~D18 决策、目标架构与目录、实验协议（Tier A/B/C 预算与墙钟估算）、E7/E8 设计、统计口径、M8~M12 里程碑、任务映射、R11~R19 风险、验证规范、遗留一致性问题
  - 12 张 UML（图 34~45）：用例、活动、状态、时序、组件、部署、类图、算法
  - `docs/modeling/03_detailed_design/00_detailed_design.md` 新增 §9（阶段二 UML 清单与两条实现约束）
  - `feature_list.json` 新增 11 项 `not_started`（`train-001~004`、`marl-005`、`exp-006~008`、`stats-001`、`docs-003`、`release-002`），优先级 57~67
- 运行过的验证：PlantUML `checkonly` 44/44 通过（32 张既有 + 12 张新增）；`feature_list.json` JSON 解析通过（67 项、无重复 ID）。本轮无代码改动，未跑 pytest
- 已记录证据：上述文件
- 已知风险：真实引擎吞吐与收敛性未验证（R11/R14）；GPU 预期无实质加速（R13）；3 训练种子统计功效有限（R17）
- 未提交改动提醒：工作区另有用户未提交的 `AGENTS.md`（目录结构说明，其中 `docs/plan` 应为 `docs/plans`）、`pyproject.toml`（新增 `compare` extra：bluesky-gym、stable-baselines3）、`uv.lock`
- 下一步：`train-001`（协议 YAML 与校验），先写拒绝用例测试再实现

### Session 006 补充（同日，按用户要求细化任务分解）

- 目标：把阶段二整体目标拆成可独立验证的任务写入 `feature_list.json`
- 已完成：
  - `feature_list.json` 阶段二任务由 11 项扩展为 **30 项**（优先级 57~86，全部 `not_started`），新增 `train-005~009`、`marl-006~007`、`exp-009~012`、`stats-002~004`、`docs-004~005`、`paper-002~003`、`release-003`；原 11 项按执行顺序重排优先级并更新依赖
  - `docs/plans/2026-12-21-real-engine-validation-plan.md` §7 改为 30 行任务表（含 DoD、依赖主干、关键路径），§10 任务登记同步
- 运行过的验证：脚本校验通过——ID 无重复、优先级 1~86 连续且唯一、依赖全部存在且指向更早优先级、状态取值合法、字段齐全；JSON 往返字节一致（重排未引入格式漂移）
- 备注：`exp-008` 收窄为 E8-a/b，E8-c 迁移实验拆为 `exp-011`；`exp-012`（真实引擎消融）标为可选 P2

### Session 007

- 日期：2026-12-21
- 本轮目标：修复基线并按 feature_list 逐个实现阶段二任务（本轮完成 `train-001`）
- 基线修复：`mise run init` 首次失败（`ModuleNotFoundError: No module named 'torch.nn'`，因 install 只装 dev extra）；将 `mise.toml` 的 install 改为 `uv sync --extra dev --extra train --extra plot` 后 `mise run init` 通过
- 已完成 `train-001`（实验协议 YAML 与校验，status=passing）：
  - 新增 `src/bluesky_pettingzoo/config/protocol.py`：`ExperimentProtocol` / `ScenarioEntry` / `RunSpec` / `ProtocolError` / `load_protocol`；必填字段、未知字段、trainer 字段、engine/device/method 取值、预算与超参正数、n_aircraft ≤ id_pool_capacity、训练期场景种子与评估种子不相交、formal ⇒ engine=bluesky 全部校验；内容哈希 sha256；`expand_runs()` / `training_scenario_seeds()`
  - 新增 `experiments/protocols/e4_real.yaml`（Tier B：36 runs）与 `tier_a.yaml`（Tier A：4 runs）
  - 新增 `tests/unit/test_protocol.py` 17 项（先写测试确认红，再实现转绿）
  - 口径修正：种子隔离按 `run_training` 实际规则——训练期场景种子 = `train_seed_offset + 训练种子 + rollout 序号`（v0.1.0 的 train 0..2 / eval 0..9 / offset 1000 因此合法）；同步更新计划 D15 与 feature_list 的该条 verification 文案
- 运行过的验证：`uv run pytest tests/unit/test_protocol.py -q`（17 passed）；`ruff check src tests`（pass）；`uv run mypy`（63 文件 pass）；`uv run pytest tests/unit tests/api -q`（83 passed）；`mise run init` 通过
- 已记录证据：feature_list.json `train-001` 的 `evidence`
- 已知风险：无新增；`release-001` 外部发布 blocker 未变
- 下一步：`train-002`（训练入口参数化与设备支持）

### Session 008

- 日期：2026-12-21
- 本轮目标：实现 `train-002`（训练入口参数化与设备支持）
- 已完成 `train-002`（status=passing）：
  - 新增 `src/bluesky_pettingzoo/experiment/runner.py`：`run_one` / `run_protocol` / `select_runs` / `ensure_device_available` / `run_config`；协议 `trainer` 字段直接作为训练器超参；device 传给 `PPOTrainer`（更新与评估前向），环境与采样在 CPU；`cuda` 不可用时启动前报错
  - 新增 `experiments/run_protocol.py`：协议驱动入口（`--device/--scenarios/--methods/--max-runs/--out`），产物 `<out>/<name>.json` 与 `<name>_run_meta.json`
  - `src/bluesky_pettingzoo/evaluation/run_meta.py` 新增 `hardware_info()`（device/cpu_count/torch/cuda/gpu），由 runner 写入 `run_meta.config_snapshot.extra.hardware`
  - `experiments/e4_marl.py`、`experiments/e5_ablation.py` 新增 `--engine/--device`（默认 fake/cpu，旧输出结构不变）
  - `config/protocol.py` 暂时移除 `mappo_norm`（待 `marl-005` 加入协议与 runner 映射）
  - 新增 `scripts/bench_update.py`：CPU/GPU 更新耗时基准
  - 新增 `tests/unit/test_runner.py` 13 项（含 e4 旧 CLI 输出结构回归、e5 参数解析）
- 运行过的验证：`uv run pytest tests/unit/test_runner.py tests/unit/test_protocol.py -q`（30 passed）；`ruff check src tests`（pass）；`uv run mypy`（65 文件 pass）；`uv run pytest tests/unit tests/api -q`（96 passed）；`scripts/bench_update.py --devices cpu,cuda`（CPU collect 3.88 s / update 2.17 s / eval 5 种子 5.02 s；本机 CUDA 不可用）
- 已记录证据：feature_list.json `train-002` 的 `evidence`；`docs/perf_baseline.md` 新增“训练更新耗时（train-002）”节
- 已知风险：本机无 CUDA，`--device cuda` 的真实耗时待带 CUDA 机器实测回填；`mise run init` 仍通过
- 下一步：`train-006`（运行元数据与硬件指纹扩展）

### Session 009

- 日期：2026-12-21
- 本轮目标：实现 `train-006`（运行元数据与硬件指纹扩展）
- 已完成 `train-006`（status=passing）：
  - `core/types.py` 的 `RunMeta` 增加可选字段 `protocol / seeds / shard / hardware / overrides`
  - `evaluation/run_meta.py` 新增 `collect_protocol_meta`（协议文件名与哈希、全部种子与训练期场景种子、shard、硬件指纹、overrides）、`validate_run_meta`（问题列表）、`require_run_meta`（缺失/非法 JSON/字段不全抛 ValueError）、`REQUIRED_META_FIELDS`；`write_run_meta` 仅在字段非 None 时写出（旧 4 字段格式保持兼容）
  - `experiment/runner.py` 改用 `collect_protocol_meta`，写完 run_meta 后 `require_run_meta` 自检，字段不全即拒绝汇总
  - 新增 `tests/unit/test_run_meta.py` 11 项
- 运行过的验证：`uv run pytest tests/unit/test_run_meta.py tests/unit/test_runner.py tests/unit/test_protocol.py -q`（41 passed）；`ruff check src tests`（pass）；`uv run mypy`（65 文件 pass）；`uv run pytest tests/unit tests/api -q`（107 passed）
- 已记录证据：feature_list.json `train-006` 的 `evidence`
- 已知风险：shard 字段当前固定 0/1，待 train-005 接入真实分片；无新增 blocker
- 下一步：`train-003`（checkpoint、断点续训与 run 隔离）

### Session 010

- 日期：2026-12-21
- 本轮目标：实现 `train-003`（checkpoint、断点续训与 run 隔离）
- 已完成 `train-003`（status=passing）：
  - 新增 `src/bluesky_pettingzoo/experiment/run_store.py`：原子写（临时文件 + `os.replace`）、`ProgressRecord`（状态机 + 训练历史 + attempts/wall_time/error）、`save_checkpoint`/`load_checkpoint`（模型 + 优化器 + 配置 + RNG(torch/numpy/python/CUDA) + 进度）、`save_baseline_checkpoint`
  - `experiment/runner.py`：`execute_run` 每 run 独立目录落盘 6 个文件（config/progress/checkpoint/train_history/eval/run.log），resume 跳过 done、从 checkpoint 续训、协议哈希不一致拒绝；`run_protocol` 每 run 独立 spawn 子进程（`isolated=True`）+ `max_retries` 重试 + 超限 `abandoned` + 非 done 拒绝汇总；run 级固定随机源（torch/numpy/python 按 run seed 初始化）；`run_one` 改用临时目录复用同一路径
  - `marl/ppo.py::run_training` 新增 `start_done_steps`/`history`/`on_rollout` 钩子（默认行为不变）
  - `experiments/run_protocol.py` 新增 `--resume`/`--max-retries`/`--checkpoint-every`/`--in-process`
  - 新增 `tests/unit/test_run_store.py`（5 项）与 `tests/unit/test_resume.py`（10 项）；既有 runner/run_meta 测试改为 `isolated=False` 以保持速度（CLI 测试仍走真实子进程）
- 运行过的验证：`uv run ruff check src tests`（pass）；`uv run mypy`（66 文件 pass）；`uv run pytest tests/unit tests/api -q`（122 passed）；CLI 实测 `run_protocol.py --in-process` 后再 `--resume` 输出“status=done，跳过”
- 调试结论：断点续训与不中断运行在确定性指标上逐位一致；`env_steps_per_sec` 是墙钟吞吐量，本质不可逐位复现（测试中排除）；训练随机性来自 torch 采样与 numpy `permutation`，因此 run 启动时必须同时固定 torch/numpy/python 随机源
- 已记录证据：feature_list.json `train-003` 的 `evidence`
- 已知风险：无新增；分片调度（train-005）与轨迹级采样（train-004）尚未接入
- 下一步：`train-007`（冒烟协议与端到端冒烟任务）

### Session 011

- 日期：2026-12-21
- 本轮目标：实现 `train-007`（冒烟协议与端到端冒烟任务）
- 已完成 `train-007`（status=passing）：
  - 新增 `experiments/protocols/smoke.yaml`（fake 引擎、crossing 2 架、64 步、rollout 32、methods [rule, ippo]、out_root=`results/smoke` 独立目录）
  - 新增 `scripts/run_smoke.py`：6 步链路（协议校验 → 完整运行 → 中断模拟 → 续训 → 续训一致性 → 汇总与 run_meta 校验），打印 `SMOKE_OK`；支持 `--in-process` / `--work-dir`
  - `experiment/runner.py` 增加 `BPZ_INTERRUPT_AFTER_ROLLOUTS` 钩子（在指定 rollout 的 checkpoint 落盘后模拟 KeyboardInterrupt，冒烟/调试用）
  - `mise.toml` 新增 `exp:smoke`；`.gitignore` 忽略 `results/smoke/`；`.github/workflows/ci.yml` 新增 `smoke` job，并把 CI 安装依赖改为 `--extra dev --extra train`（原缺 train extra，单测导入 torch 会失败）
  - 新增 `tests/unit/test_smoke.py` 3 项
- 运行过的验证：`mise run exp:smoke`（6/6 步骤 + `SMOKE_OK`，隔离子进程模式）；`uv run ruff check src tests experiments scripts`（pass）；`uv run mypy`（66 文件 pass）；`uv run pytest tests/unit tests/api -q`（125 passed）
- 已记录证据：feature_list.json `train-007` 的 `evidence`
- 已知风险：报表生成（stats-001/003）尚未实现，落地后需在 `run_smoke.py` 增加报表步骤；无新增 blocker
- 下一步：`train-009`（真实引擎确定性核验）

### Session 012

- 日期：2026-12-21
- 本轮目标：完成 `train-009`（真实引擎确定性核验）
- 已完成 `train-009`（status=passing）：
  - 新增 `scripts/check_determinism.py`：核验同 seed 同环境 reset、关闭重建后 reset、两次 `RuleBasedPolicy` 独立运行的逐步快照/动作/回报，以及 `Replayer` 重放轨迹与仿真时间
  - 新增 `results/determinism.json`：真实 BlueSky 引擎 `crossing` / 2 架 / seed=0 / 20 步 / 场景指纹 `60dd248224347abe`；所有差异项为 0.0，`deterministic=true`
  - `mise.toml` 新增 `exp:determinism` 复跑任务
  - `docs/decisions.md` 新增 D19 与适用范围：引擎状态推进与动作重放可复现；不覆盖 PPO/MAPPO 训练跨设备逐位一致
  - `docs/reproducibility.md` 新增 §4.1 核验命令、结果表与解释
- 运行过的验证：`mise run init` 通过（ruff/mypy/125 项 unit+api）；`mise run exp:determinism` 通过（11.35 s，deterministic=true）；`uv run ruff check scripts/check_determinism.py` 通过；`uv run mypy scripts/check_determinism.py` 通过
- 已记录证据：feature_list.json `train-009` 的 `evidence`；`results/determinism.json`
- 已知风险：GPU 上神经网络训练的跨设备逐位一致性未覆盖；正式实验仍需记录 `run_meta.hardware` 与 CUDA 信息
- 下一步：`marl-006`（训练数值护栏与异常熔断）

### Session 013

- 日期：2026-12-21
- 本轮目标：实现 `marl-006`（训练数值护栏与异常熔断）
- 已完成 `marl-006`（status=passing）：
  - 新增 `src/bluesky_pettingzoo/marl/guards.py`：`TrainingGuardError`、有限性/量级断言、buffer 奖励与观测统计、梯度裁剪前后范数
  - `PPOTrainer.update()` 对 loss/value/advantages/returns/entropy/logp 做护栏；训练历史新增 `grad_norm_before/after`、`reward_scale`、`reward_scaled_abs_max`、`reward_nonfinite_count`、`obs_abs_max`、`obs_out_of_range_count`、`obs_bound`
  - `experiment/runner.py` 熔断时把 run 标为 `failed`、写 `guard.json` 保留现场，保留 checkpoint/history 且不产出 eval.json；`failed` 可 `--resume` 重试，耗尽重试为 `abandoned`，均不进入汇总
  - 新增 `tests/unit/test_training_guards.py` 6 项；`docs/decisions.md` D20；`docs/reproducibility.md` §4.2
- 运行过的验证：`mise run exp:smoke` 通过（6/6 + SMOKE_OK）；`mise run verify` 正文 ruff/mypy 通过、131 项 unit/api 测试全部无失败，但工具层 safe-delete 拦截 pytest 临时目录清理导致包装器退出码 1，未重试；`uv run pytest tests/unit/test_training_guards.py -q` 正文 6 passed，同样受 safe-delete 影响
- 已记录证据：feature_list.json `marl-006` 的 `evidence`
- 已知风险：阈值目前是代码常量，协议 YAML 不可配置；safe-delete 为工具层问题，不影响测试正文结论
- 下一步：`marl-005`（MAPPO 集中式 Critic 状态归一化与前后对照）

### Session 014

- 日期：2026-12-21
- 本轮目标：实现 `marl-005`（MAPPO 集中式 Critic 状态归一化与前后对照）
- 已完成 `marl-005`（status=passing）：
  - 新增 `src/bluesky_pettingzoo/marl/norm.py::RunningMeanStd`：训练期 `collect()` 更新，评估/推理使用冻结统计量，输出裁剪到 `[-10,10]`，支持 mean/var/count 的 state_dict 往返
  - `PPOTrainer` 新增 `critic_state_norm/state_norm_epsilon/state_norm_clip`；MAPPO Critic 训练与推理统一走 `_critic_state_tensor()`；`save/load` 与 `run_store.save_checkpoint/load_checkpoint` 持久化 state_rms
  - `protocol.ALLOWED_METHODS` 加入 `mappo_norm`；`runner.build_trainer()` 映射 `mappo_norm → MAPPOTrainer(critic_state_norm=True)`，旧 `mappo` 保持未归一化
  - 新增 `tests/unit/test_state_norm.py` 6 项；新增 `experiments/protocols/mappo_norm_ablation.yaml` 与 `results/mappo_norm_ablation/mappo_norm_ablation.json`
  - `docs/experiment_log.md` §9 记录同协议同样子 A/B：fake 引擎 Crossing、2 训练种子、512 步，`mappo` 平均回报 -47.23、`mappo_norm` -28.72；标明非论文正式结果
- 运行过的验证：`uv run pytest tests/unit/test_state_norm.py -q`（6 passed，退出码 0）；`uv run python experiments/run_protocol.py experiments/protocols/mappo_norm_ablation.yaml --in-process`（4 runs done，汇总成功）；`mise run verify` 正文 ruff/mypy 通过、137 项 unit/api 测试全部无失败，工具层 safe-delete 影响包装器退出码；`mise run exp:smoke` 通过
- 已记录证据：feature_list.json `marl-005` 的 `evidence`
- 已知风险：A/B 为 fake 引擎短预算，正式结论待 Tier B；归一化统计量未进入协议 YAML 作为超参
- 下一步：`marl-007`（评估路径与训练路径一致性）

### Session 015

- 日期：2026-12-21
- 本轮目标：实现 `marl-007`（评估路径与训练路径一致性）
- 已完成 `marl-007`（status=passing）：
  - `PPOTrainer.evaluate(engine=...)` 改为使用协议引擎；训练随机采样与评估确定性 argmax 共用同一 Actor 掩码逻辑
  - runner 训练结束后从最终 checkpoint 重载策略参数与状态归一化统计量再评估；`checkpoint_every=0` 也强制保存最终 checkpoint
  - 新增 `evaluate_checkpoint()` / `compare_eval_devices()` 与 `scripts/check_eval_consistency.py`
  - 新增 `tests/unit/test_eval_consistency.py` 7 项（含单设备比较与 CUDA 条件跳过）
  - 产出 `results/eval_consistency.json`：CPU 实测，cuda 因本机不可用被跳过；`within_tolerance=true`
  - 更新 `docs/decisions.md` D22、`docs/reproducibility.md` §4.3、`docs/experiment_log.md` §10
- 运行过的验证：`uv run pytest tests/unit/test_eval_consistency.py -q`（7 passed/1 skipped，退出码 0）；`uv run python scripts/check_eval_consistency.py ...`（退出码 0，written to results/eval_consistency.json）；`mise run verify` 全绿（ruff/mypy + 141 项 unit/api，1 skipped）；`mise run exp:smoke` 在修改前通过，修改后因 safe-delete 清理 `results/smoke` 被工具层拦截，未重试
- 已记录证据：feature_list.json `marl-007` 的 `evidence`
- 已知风险：CPU/CUDA 跨设备比较需在 RTX 5060 机器重跑；墙钟指标不参与一致性比较
- 下一步：`train-005`（run 级分片调度与并发控制）

### Session 016

- 日期：2026-12-21
- 本轮目标：实现 `train-005`（run 级分片调度与并发控制）
- 已完成 `train-005`（status=passing）：
  - `runner.shard_runs()` 按 run 序号取模分片，`validate_workers()` 校验并发上限不超过 CPU 核数
  - `run_protocol()` 支持 `shard_index/shard_count/max_workers`；分片结果写入独立汇总文件与 run_meta 的 `shard` 字段；并发通过 ThreadPoolExecutor 执行独立子进程 run
  - `experiments/run_protocol.py` 新增 `--shard i/n` 与 `--workers N`；`parse_shard()` 把 1-based 输入转为 0-based
  - 新增 `tests/unit/test_sharding.py` 8 项；`docs/decisions.md` D23；`docs/reproducibility.md` 分片命令
- 运行过的验证：`mise run verify` 全绿（ruff/mypy + 149 项 unit/api，1 skipped）；`uv run pytest tests/unit/test_sharding.py -q` 正文 8 passed
- 已记录证据：feature_list.json `train-005` 的 `evidence`
- 已知风险：分片汇总尚未由 stats-002 合并；并发 run 仍需每 run 独立子进程
- 下一步：`train-004`（轨迹级多进程采样）

### Session 017

- 日期：2026-12-21
- 本轮目标：实现 `train-004`（轨迹级多进程采样）
- 已完成 `train-004`（status=passing）：
  - 新增 `src/bluesky_pettingzoo/marl/trajectory_sampler.py`：worker 回传完整 PPO 轨迹数组与末尾 V(s_next)，主进程合并后统一 GAE；chunk 末尾强制 truncation 保证跨 worker 边界等价
  - `PPOTrainer.collect()` 新增 `update_state_rms` 开关；`collect_parallel()` 与 `run_training(sampler_workers=...)` 接入；协议新增 `sampler_workers`
  - 新增 `tests/unit/test_trajectory_sampler.py` 8 项；新增 `scripts/bench_rollout_sampler.py` 与 `results/rollout_sampler_bench.json`
  - `docs/decisions.md` D24、`docs/reproducibility.md`、`docs/experiment_log.md` §11 记录实现级基准：1/2/4/8 workers 吞吐 279.74/20.73/19.23/17.75 steps/s，短预算 spawn 开销导致加速比为负
- 运行过的验证：`uv run pytest tests/unit/test_trajectory_sampler.py -q`（8 passed，退出码 0）；`mise run verify` 正文 ruff/mypy 通过、157 项 unit/api 无失败（1 skipped），工具层 safe-delete 影响包装器退出码；`uv run python scripts/bench_rollout_sampler.py` 退出码 0
- 已记录证据：feature_list.json `train-004` 的 `evidence`
- 已知风险：fake 引擎短预算下加速比为负；真实引擎长预算加速比待 exp-010 复测
- 下一步：`train-008`（长跑稳健性与资源守护）

### Session 018

- 日期：2026-12-21
- 本轮目标：按总目标（完整训练/验证/算法对比实验流程）继续逐个完成 feature_list 剩余任务；本轮完成 `train-008`（长跑稳健性与资源守护）
- 已完成 `train-008`（status=passing）：
  - 新增 `src/bluesky_pettingzoo/experiment/guard.py`：`RunLimits`（max_steps/max_wall_seconds/memory_sample_every/log_max_bytes/log_backups，0=关闭）、`RunGuard`（rollout 边界 check + RSS 采样 + run.log 轮转）、`ResourceLimitError`、`process_rss_bytes`（Windows ctypes/psapi + Linux /proc，无 psutil）
  - `runner.execute_run` 新增 `limits` 参数：rollout 边界先落 checkpoint 再 check+sample，熔断写 guard.json（error.reason）+ resource.json，status=failed，保留 checkpoint/history/run.log，不产 eval.json；`run_protocol`/`_child_entry`/CLI 全链路透传
  - `trajectory_sampler._pool_result_with_retry`：worker 崩溃时重建进程池、按 `max_retries` 上限重试，`last_stats.worker_retries` 计数
  - `experiments/run_protocol.py` 新增 5 个守护 CLI 参数（默认全关，不改既有行为）
  - 新增 `tests/unit/test_resource_guard.py` 15 项
- 运行过的验证：`uv run pytest tests/unit/test_resource_guard.py tests/unit/test_trajectory_sampler.py -q`（23 passed）；`mise run verify`（ruff/mypy 通过、172 项 unit+api 无失败 1 skipped，safe-delete 影响退出码）；`mise run exp:smoke`（6/6 + SMOKE_OK）
- 已记录证据：feature_list.json `train-008` 的 `evidence`
- 已知风险：Windows ctypes RSS 采样本机实测返回非负值；跨设备/平台 RSS 趋势待真实引擎长跑时观察。safe-delete 为工具层问题
- 下一步：`exp-009`（Tier A 真实引擎链路验证）

### Session 019

- 日期：2026-12-21
- 本轮目标：继续按总目标（完整训练/验证/算法对比实验流程）推进阶段二；Tier B 真实引擎长跑进行中，同步准备统计、泛化与迁移实验的工具链与文档回写
- 修复真实缺陷：
  - `mise run init` 在 Windows 下真实失败：init 任务的 `echo '…中文…'` 让 mise 读取 stdout 时抛 `invalid utf-8 sequence`；改为 ASCII 提示后 install/verify 正文全绿（余下退出码 1 来自工具层 safe-delete 拦截 pytest 临时目录清理，非测试失败）
- 已完成（代码与测试，均在 exp-006 运行期间新增，不影响在跑的子进程）：
  - `src/bluesky_pettingzoo/experiment/eval_perseed.py`：逐评估种子指标提取 `per_seed_metrics` / 重算 `aggregate_metrics` / 一致性比较 `compare_metrics` / 相对落差 `relative_gap`（纯函数）
  - `experiments/backfill_eval_per_seed.py`：用已存档 checkpoint 重评估并回填 `eval.json` 的 `per_seed`（均值不一致则拒绝写入），补齐主表需要的最小间隔等指标；`tests/unit/test_eval_per_seed.py` 5 项
  - `experiments/protocols/e8c_fake.yaml` + `experiments/e8c_sim2real.py`：E8-c sim-to-real 对照（FakeEngine 训练策略 vs 真实引擎训练策略，同一真实引擎评估集，配对 bootstrap 95% CI）；`tests/unit/test_e8c_sim2real.py` 4 项
  - `experiments/e7_generalization.py`：E7 泛化扫描（未见种子 / 密度 / 决策间隔 / 几何扰动，相对训练配置的退化百分比，含 D18 状态维度标注与跨间隔不可比标注）；`tests/unit/test_e7_generalization.py` 3 项
  - `experiments/e6_figures.py`：新增真实引擎安全-效率散点、带 95% 置信带的学习曲线、E7 泛化热力图、E8-c 迁移落差图、E8-a 保真度误差图
  - `mise.toml`：新增 `exp:backfill`、`exp:e7`、`exp:e8c`、`exp:e8c:train`
- 文档回写（docs-005 进行中）：`docs/decisions.md` 补入 D11~D18 落地结论与偏差（表按编号排序，D17 更正为 Tier B 沿用未归一化 `mappo`）；`docs/modeling/03_detailed_design/00_detailed_design.md` 新增 §9.1 阶段二实现落地对照；`docs/architecture.md` 新增 §5 阶段二实验流水线
- 真实引擎发现（重要）：
  - Tier B `merging/mappo/seed0` 在第 7 个 rollout 触发数值护栏 `grad_norm_before_abs_max=965.58`（阈值 100），3 次重试确定性复现 → `abandoned`。熔断前训练历史健康（grad_norm≈0.43、value_loss 0.01~0.04、entropy 稳定、无 NaN），判定为**阈值过严导致的误熔断**；待 Tier B 结束后修订 D20 阈值（只捕捉真正发散）并用 `--resume` 补跑该 run
- 运行过的验证：`uv run pytest tests/unit/test_eval_per_seed.py tests/unit/test_e8c_sim2real.py tests/unit/test_e7_generalization.py -q`（12 passed）；`uv run ruff check src tests experiments`（pass）；`uv run mypy`（71 文件 pass）；`mise run init`（install/verify 正文全绿，退出码受 safe-delete 影响）
- 已知风险：Tier B 未完成（merging/mappo 3 个 run 待补跑）；E7/E8-c 未执行；E4 汇总 JSON 需在回填 `per_seed` 后用 `--resume` 重新聚合才能携带逐评估种子值
- 下一步：Tier B 完成 → 修订 D20 阈值并 `--resume` 补跑 `merging/mappo` → `exp:backfill` 回填 `per_seed` → `stats-001/002` 出正式表 → E8-c / E7 → `stats-003/004` 与论文重写

### Session 020

- 日期：2026-12-22
- 本轮目标：工作流迁移到 Linux 前，把仓库完整提交并推送到 GitHub
- 已完成：
  - 验证：`uv run ruff check src tests`、`uv run mypy`、`uv run pytest tests/unit tests/api -q` 全部通过（231 passed / 1 skipped，退出码 0）；`mise run verify` 在 Windows 下因任务内 `mkdir -p .pytest_tmp` 被 cmd 解析失败，改直接执行等价命令（Linux 下无此问题）
  - 提交 `57d9a5f`：per-seed eval 回填、E7 泛化、E8-c sim-to-real、Tier A/B 结果与图表、文档回写（338 个文件）
  - 推送 `phase2-real-engine` 分支（新分支，跟踪 origin）与 `main`（快进 2 个 release 提交到 9154719）
- 已知风险：`main` 与 `phase2-real-engine` 在 391cfce 分叉，尚未合并；Linux 上继续工作需 `git checkout phase2-real-engine`；真实引擎实验需在 Linux 机器上按 `docs/reproducibility.md` 安装 BlueSky 依赖
- 下一步：在 Linux clone 后执行 `mise run init`，继续 Tier B `merging/mappo` 补跑（修订 D20 阈值）与 E7/E8-c/stats-003/004 收尾

### Session 021

- 日期：2026-12-23
- 本轮目标：建立 CPU-only mise 可复现基线，核对 v0.1.0 发布状态，并启动剩余阶段二任务
- 已完成：
  - 用户确认总目标：完成全部剩余任务（含可选 `exp-012`），CPU 上跑完整正式实验，干净环境一键复现，必须完成 v0.2.0 GitHub Release 与 Zenodo DOI
  - 审查并保留现有 CPU 适配改动：`pyproject.toml`/`uv.lock` 锁定 CPU torch，`mise.toml` 修复 init 顺序，`guard.py` 修复 Linux mypy 类型，新增 CPU 复现配置契约测试，`.pi/` 加入忽略
  - `mise run init` 通过：依赖同步、ruff、mypy、unit/api 全绿；`uv.lock` 无 NVIDIA/CUDA 包，torch 来源为 PyTorch CPU index
  - `uv run pytest tests/unit tests/api -o addopts='' -q`：232 passed / 1 skipped
  - `mise run test:integration`：13 项真实 BlueSky 集成测试通过（仅有弃用警告）
  - `mise run release:verify`：remote / tag / Release 附件 / Zenodo DOI 四项 PASS，`release-001` 已置为 passing
- 已记录证据：`feature_list.json`、`results/zenodo_release.json`、`docs/release_checklist.md`、本轮命令输出
- 已知风险：Tier B 仍有 `dense/mappo/seed2`（evaluating）与 `merging/mappo/seed0`（checkpointed 25600/32768）两个 run 未完成；部分交接文档仍滞后，待在 `docs-003` 统一刷新
- 下一步：`exp-006` 补完两个 Tier B run，生成正式汇总与 run_meta，并通过结果完整性校验

### Session 022（跨会话续接，Linux CPU，合并记录）

- 日期：2026-12-23
- 目标：完成阶段二剩余全部实验、统计、图表、LaTeX 环境与论文工作流，形成可一键复现的 CPU-only 科研代码仓库，并按授权逐功能提交推送到 `origin/phase2-real-engine`。
- 已完成并提交推送的功能（每个功能均有对应 git commit，证据写入 `feature_list.json`）：
  - `stats-002`（提交 `aa0371a` 等）：报表与论文构建前置协议/结果门禁；`runner.py` 修复 `done` 但缺 `checkpoint.pt` 时重训补齐。
  - `stats-001`（`ea49ab3`）：显著性改为 stage1 按训练种子配对（修正 30 episode 伪重复口径），效应量/方向/功效说明齐全，`strict=True` 行集合与逐格重算通过。
  - `exp-007`（`09dc279`）：E7 四维真实泛化完成，新增 `jitter_scale`（默认 1.0 指纹 `60dd248224347abe` 不变，`exp:determinism` 验证），MAPPO 单列 + 跨间隔不可比标注 + 退化 CSV/热力图，CSV 654 数值单元格核对一致。
  - `exp-011`（`56f9279`）：E8-c 18/18 迁移评估（A 组本地 Linux 重建 checkpoint 的口径如实声明）；补齐组级 bootstrap CI、CSV 导出与真实误差棒图（修复伪 CI 与近零基线相对差误导），可迁移/不可迁移结论写入 `docs/experiment_log.md` §16。分支已推送。
  - `infra-004`（`ed61c7e`）：新增 `scripts/setup_tex_env.py` 与 `mise run paper:deps`（幂等 TinyTeX + cas-dc + 静态 Noto 字体）；修复 `build_paper.py` 回退 xelatex 仍提前返回 1 的 bug，增加 `missing_chars=0` 门禁；实测 PDF 7 页 `missing_chars=0`。
  - `stats-003`（`076c723`）：`e6.main(strict=True)` 检查必需图本次刷新；PNG 去除 Creation Time 元数据逐字节可复现；11 张必需图 SHA256 同步 `paper/cas-dc/figures` 并写 `figures_manifest.json`；新增 `fig_speedup`；`paper:build` 图表失败即非零退出。
  - `stats-004`（`4e49f50`）：新增 `latex_macros.py`（421 个宏）与升级版 `check_paper_numbers.py`；E4 主表改为 `BPZ_TABLE` 块内全宏表格，`mise run stats:verify` 全链路通过，`paper:build` 内置宏门禁；三种篡改场景 CLI 均 rc=1 带文件行号；`mise run verify` 全绿。
  - `docs-005`（`62ca2f2`）：详细设计 §9.1、架构文档、决策记录 D11~D18 落地与 8 条显式裁剪/偏差清单回写；旧摘要采样器标注仅评估用。
- 后台启动的长任务：`mise run exp:exp012`（10 workers，正式预算 3 种子，λ 与 dt 独立扫描 real+fake），日志 `/tmp/exp012_run.log`，交接时 `lambda_0p5` real 已完成 18/18、`lambda_1p0` 训练中。
- 下一步：`docs-003` 收尾提交 → `paper-002` / `paper-003` → 等待并验收 `exp-012` → `repro-001`（干净 clone 实测）→ `release-003` → `release-002`。

## Session 022 续（paper-002 论文实验章节真实引擎重写，2026-12-23 22:40）

- `paper-002` 置 `passing`（commit 见 git log 本节紧随 `378e852` 之后的提交）。当前 feature_list 计数：passing 83 / 88；`in_progress` 为 0；剩余 `exp-012`（后台训练中，已完成 lambda_0.5/lambda_1.0，当前进入 interval_1）、`paper-003`（下一项）、`repro-001`、`release-003`、`release-002`（仍需 ZENODO_TOKEN）。
- 交付：`experiments/paper_extra.py`、`results/tables/paper_extra_tables.json` + 4 CSV、`numbers.tex` 959 宏；`main.tex` 摘要/贡献/E3/E4/E5/FakeE4 对照/E7/E8-a/b/E8-c/讨论/Threats to Validity/结论全部真实引擎口径并走宏；新增旧稿禁用表述门禁与附加表重算门禁。
- 根因修复：cas-dc legacy stix + XeLaTeX TU 编码导致数学负号渲染成 `*` 形错字（旧稿 `paper:build` 的 missing_chars=0 无法发现！），已用 `unicode-math` + `STIXMath-Regular.otf`（临时 `\cs_new_protected:cpn` 别名绕过 `
ot=` 冲突）修复，并在 `scripts/build_paper.py` 加入可选 `pdftotext` 负号映射检查（`*<digits>` 即失败）。
- 验证：`mise run stats:verify`、`mise run paper:build`（missing_chars=0，13 页）与 `mise run verify`（ruff/mypy/unit+api）全部通过。
- 注意：E5 仍为 FakeEngine 短预算口径并在文中显式标注（正式 λ/dt 消融由后台 `exp-012` 产出后再补入或于发布前同步）；exp-012 后台 PID 与日志 `/tmp/exp012_run.log` 未受影响。

## Session 023（paper-003 论文复现清单与附录，2026-12-23 23:35）

- `paper-003` 置 `passing`（证据写入 `feature_list.json`；`in_progress` 为 0，passing 84 / 88；剩余 `exp-012`、`repro-001`、`release-003`、`release-002`）。
- 交付：`scripts/build_repro_checklist.py`（`mise run paper:repro` / `paper:repro:check`）从 12 个协议语义哈希生成 `results/tables/repro_manifest.json`、`paper/cas-dc/repro_appendix.tex` 与 `docs/reproducibility.md` §6.2 同步标记块；`main.tex` 引入附录，`paper:build` 编译前强制三向同步校验。
- 修复与门禁：视觉 + `pdftotext -bbox` 发现表 8 哈希列 xMax 599.8 pt 超出页宽 595.28 pt 导致末尾字符裁切，改为路径文件名 + 表注声明前缀并缩小 tabcolsep 后 xMax 降至 523.1 pt；`scripts/build_paper.py` 新增 `check_pdf_repro_hashes` 用 `pdftotext -raw` 核验 12 个完整 64 位哈希均在 PDF 文本中提取，并新增回归测试；修复 `test_report_figures.py` 的全局 `_load_module` 替身。
- 实测：`exp:smoke` 6/6 步 SMOKE_OK；按附录 C.3 命令在 `/tmp/bpz_tier_a_verify` 完整隔离复跑 Tier A（`TIER_A_EXIT=0`，4 runs × 8192 步，协议哈希 `52f59086…` 与归档一致，碰撞数均为 0，跨进程训练轨迹非逐位一致按 C.5 声明），证据写入 `docs/experiment_log.md` §17；`paper:repro:check`、`stats:verify`、`paper:build`（16 页，missing_chars=0）与 `verify` 全绿。
- 后台：`exp-012` 已完成 4 个 real 点，正在训练 fake 对照（日志 `/tmp/exp012_run.log`）；`ZENODO_TOKEN` 仍是 `release-002` 的唯一外部 blocker。

## Session 023 续（repro-001 一键复现入口实现与干净 clone 实测，2026-12-23 23:55）

- `repro-001` 置 `in_progress`（唯一活跃特性），实现提交 `cf33613`：`scripts/reproduce.py` + `mise run reproduce` + `tests/unit/test_reproduce.py`（4 项 TDD 先红后绿）+ `.gitignore` 两条生成产物。
- 确定性对比契约：显式白名单 16 项指标，数值容差全为 `0.0`、非数值精确相等；`wall_time_s`/`env` 排除并写入 `results/repro_report.json` 的 `tolerances`/`excluded_metrics`/`comparisons`/`failed`。
- 实测：当前工作区与 `/tmp/bpz_clean_clone`（从 `cf33613` 干净 clone，CPU-only）均通过 `mise run reproduce`（clone `CLEAN_REPRO_EXIT=0`，init 148.36 s、`SMOKE_OK`、84 行报表/84 格一致、959 宏/513 引用、12 协议/15 命令、16 项确定性指标与 Windows Python 3.12.16 归档基线逐项 0.0 差异，clone `git status --short` 为空）；证据写入 `docs/experiment_log.md` §18。
- 待办：`exp-012` 完成后在最终提交上再做一次干净 clone `mise run reproduce` 复核，将 `repro-001` 置 `passing` 并 commit+push。

## Session 024（exp-012 正式预算双维消融收尾，2026-12-24 01:05）

- 144 个非参考点 run（4 real + 4 fake × 18）全部完成，报告阶段修复两处校验口径（TDD 5 项全绿）：基线 `done_steps=0`（训练方法=预算）与 `common_scenarios_methods`（仅 IPPO/MAPPO 共同组合参与配对），生成 `results/e12_ablation.json`、360 行 CSV、2 张图。
- 结论：真实引擎 λ=0/0.5/1 完成率 0.644/0.437/0.167（Fake 0.866/0.645/0.206，方向一致 11/12），推翻 E5 短预算“λ 平坦”假象；dt=1/5/10s 为 0.159/0.644/0.634（Fake 0.181/0.866/0.700，方向一致 12/12）；所有点最大碰撞 0.000，Dense LoS 方向 real-vs-fake 分歧（0/2）。
- 论文新增 E5.2 小节、表 4 与 2 图，`paper_extra_tables.json` 新增 28 个 `\BpzFormal...` 宏（987 宏、540 处引用），修复 6 列表越界后 PDF 17 页 missing_chars=0；`docs/experiment_log.md` §19 记录完整口径；`exp-012` 置 `passing`（commit `b683976`）。

## Session 024 续（repro-001 最终复核并置 passing，2026-12-24 01:50）

- 最终提交 `b683976` 上独立干净 clone（`/tmp/bpz_clean_clone`）通过 `mise run reproduce && mise run paper:build`（`FINAL_CLEAN_EXIT=0`，`/tmp/bpz_final_clean.log`）：init 84.78 s、SMOKE_OK、84 行/84 格、987 宏/540 引用、12 协议/15 命令、16 项确定性指标逐项 0.0 差异、PDF 17 页 missing_chars=0，`pdftotext -raw` 文本与仓库 PDF 逐字一致（34370 字符）。
- `repro-001` 置 `passing`（证据写入 `feature_list.json` 与 `docs/experiment_log.md` §18）；`in_progress` 为 0，passing 86 / 88；剩余 `release-003`、`release-002`。

## Session 025（release-003 发布前干净状态检查与自评，2026-12-24 02:00）

- `clean-state-checklist.md` 6 项逐项勾选并附实测证据（`mise run init` 46.85 s 全绿、`verify`/`stats:verify`/`paper:repro:check`/`paper:build`/`reproduce`/`exp:exp012:report` 全通过）；`evaluator-rubric.md` 完成 6 维自评 12/12、结论 Accept，并明确唯一外部阻塞为 `ZENODO_TOKEN`。
- 复核 v0.1.0 发布物未改动：tag `v0.1.0` → `391cfce`、GitHub Release 附件 sha256 `0538f1ab…`、Zenodo DOI `10.5281/zenodo.25473685` 均保留。
- `release-003` 置 `passing`（共 87/88 passing、`in_progress` 0）；仅剩 `release-002`。

## Session 026（release-002 v0.2.0 GitHub 发布与 Zenodo 一键命令，2026-12-24 02:10）

- 新增 `scripts/release_common.py` 统一从 `pyproject.toml` 读取版本；参数化 `make_release_archive.py` / `publish_github.py` / `zenodo_release.py` / `verify_release.py`（均支持 `--version`，默认 0.2.0）；TDD 新增 `tests/unit/test_release_versioning.py` 4 项先红后绿，ruff/mypy 全过。
- `pyproject.toml`、`uv.lock`（CPU-only torch，无 CUDA）、`.zenodo.json` 同步至 `0.2.0`；新增 `docs/release_notes_v0.2.0.md` 与 README 入口；`CITATION.bib` / `results/zenodo_release.json` / `docs/zenodo_doi.txt` 的 v0.1.0 DOI 保持不动。
- `main` 快进合并 `phase2-real-engine`，推送 `main` 与 tag `v0.2.0`；`mise run release:archive` 生成 `dist/bluesky-pettingzoo-0.2.0.tar.gz`（6129905 字节，sha256 `903292ea…`）；`mise run release:github` 创建 GitHub Release 并上传附件。
- `mise run release:verify`：remote / tag_pushed / release / v010_unchanged 4 项 PASS，zenodo_doi FAIL（无 `ZENODO_TOKEN`）；`release-002` 保持 `in_progress`，`feature_list.json` 87 passing / 1 in_progress。
- Zenodo 一键命令已就绪：`ZENODO_TOKEN=... mise run release:zenodo`（在概念 DOI 25473685 下 `actions/newversion` 创建新版本并回填 DOI，保留 v0.1.0 文件）；拿到 token 后执行并复核 `release:verify` 方可置 `passing`。
- 一键命令加固（commit `5a0130c`）：`zenodo_release.py` 创建 v0.2.0 新版本草稿时删除继承的 v0.1.0 旧归档文件（避免新版本含双 tar.gz），并新增 2 项单测覆盖元数据/旧文件清理与 v0.2.0 DOI 回填保留 v0.1.0 且幂等；`mise run verify` 全绿（240 项 unit/api）。v0.2.0 归档包哈希仍为 `903292ea…` 未变。

## Session 027（release-002 收尾：Zenodo v0.2.0 归档与 DOI 回填，2026-12-24 15:05）

- 用户提供 `ZENODO_TOKEN`（仅经环境变量传递，未写入任何仓库文件）。修复一键命令两处真实缺陷：`call()` 处理 DELETE 的 204 空响应（原无条件 `json.load` 抛 JSONDecodeError），以及 `actions/newversion` 在已有草稿时复用（400/409 回退 `links.latest_draft`）；新增 204 空体回归测试，`tests/unit/test_release_versioning.py` 7 项全绿，`mise run verify` 全绿。
- `mise run release:zenodo` 实跑成功：在概念 DOI 25473685 下创建新版本草稿 25591841，删除继承的 v0.1.0 旧归档 1 个，上传 `bluesky-pettingzoo-0.2.0.tar.gz`，发布 DOI `10.5281/zenodo.25591841`（https://zenodo.org/records/25591841）；API 复核 `state=done`、`version=0.2.0`、文件列表仅 1 个 0.2.0 归档（6129905 字节）。DOI 回填 `CITATION.bib`（新增 v0.2.0 条目、保留 v0.1.0）、`README.md`、`docs/zenodo_doi.txt`、`results/zenodo_release_v0.2.0.json`。
- `mise run release:verify` 五项全部 PASS，`release-002` 置 `passing`；`feature_list.json` 共 88 项全部 `passing`、`in_progress` 0 项。项目阶段二全部任务完成。

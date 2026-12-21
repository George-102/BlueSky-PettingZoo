# 阶段二计划：真实 BlueSky 引擎上的完整实验验证流水线

**日期**：2026-12-21
**状态**：计划与建模已完成，实现未开始（本轮不写代码）
**输入**：v0.1.0（本地 tag `v0.1.0` → `391cfce`；仓库内无外部发布记录）、`docs/plans/2026-12-20-bluesky-pettingzoo-plan.md`（D1~D10）、`docs/experiment_log.md`、`docs/modeling/`
**输出**：本计划 + 12 张 UML（图 34~45）+ `feature_list.json` 新增 30 项（`not_started`，优先级 57~86）

---

## 0. 结论摘要

**目标**：把仓库从"FakeEngine 上跑通过全量实验"升级为"真实 BlueSky 引擎上可复现、可续训、可统计辩护的完整实验流水线"，覆盖训练 → 评估 → 算法对比 → 统计检验 → 泛化与保真度 → 报表归档。

**三个必须先解决的结构性缺口**（已核查代码确认）：

| # | 缺口 | 证据 | 后果 |
| --- | --- | --- | --- |
| G1 | 训练/评估引擎写死 `engine="fake"`，训练器 `device` 默认 `"cpu"` 且脚本未传 | `experiments/e4_marl.py` L107/L111/L124；`experiments/e5_ablation.py` L29/L45；`src/bluesky_pettingzoo/marl/ppo.py` L35 | 无法在真实引擎与 GPU 上训练；GPU 即使装好也不会被使用 |
| G2 | 现有多进程采样器不能用于 PPO 训练 | `src/bluesky_pettingzoo/wrappers/multiprocess.py`：worker 动作为 `argmax`（确定性），只回传 `seed/steps/episode_return/sim_time/wall_time` | 缺少 obs/actions/logp/values/rewards/term/trunc/valid/state，无法填充 `RolloutBuffer` |
| G3 | 无 checkpoint 落盘、无续训、无 run 隔离、无统计检验 | `PPOTrainer.save/load` 存在但 `e4_marl.py` 未调用；`results/` 仅有聚合 JSON | 数十小时长跑中断即全损；结论只有 mean±std，无法回应显著性质疑 |

**预算结论**：推荐档（Tier B）约 **46.5 万 env steps**；单进程约 **43 小时**；按 run 级并行 8 进程约 **6~8 小时**（需 M9 实测加速比校正）。GPU 只影响 PPO 更新（网络为 `[64,64]` MLP），**预期无实质加速，必须实测并如实报告**。

**范围纪律**：不新增算法（保持 Random / Rule / IPPO / MAPPO 四方法）；不改观测/动作/奖励默认值与训练超参；不重跑 E1/E2（除吞吐复测）；唯一算法侧改动是 MAPPO 集中式 Critic 的状态归一化（D17）。

---

## 1. 现状核查（已验证事实）

| 事实 | 证据 | 对阶段二的影响 |
| --- | --- | --- |
| E4/E5 全量结果均在 FakeEngine 上 | `docs/experiment_log.md` §5/§8 | 论文主结果需在真实引擎上重做，v0.1.0 结果降级为"FakeEngine 口径" |
| 真实引擎吞吐 2.9~3.5 env steps/s，N=1..100 平坦 | `docs/experiment_log.md` §4、`results/e3_perf.json` | 预算规划用 3.0 steps/s 常数；并行是唯一加速手段 |
| 真实引擎 MARL 仅冒烟（16~80 步） | `docs/experiment_log.md` §8、`tests/integration/test_bluesky_adapter.py::test_marl_training_on_bluesky_engine` | 真实引擎收敛性未知，是阶段二的核心风险（R14） |
| BlueSky 为进程级单例 | D1、`tests/integration` 隔离测试 | 并行只能多进程；每进程独立实例 |
| `env.state()` 维度 = `1 + 13N`，`N = len(possible_agents)` 由**构造时** `n_aircraft` 决定，`reset()` 不改变 N | `core/parallel_env.py` L71/L111~L116/L199 | 密度泛化会改变 MAPPO Critic 输入维度 → 需 D18 规则 |
| 观测维度与 N 无关（own 13 + K×11 + mask） | `observations/`、README | IPPO / Rule / Random 可直接跨密度评估 |
| 评估与安全判定独立于奖励 | `evaluation/`（SafetyMonitor、Evaluator、MetricsAggregator） | 评估口径可原样复用，无需改指标定义 |
| 训练预算与超参已冻结并记录 | `experiments/e4_marl.py` `FULL_TRAIN_STEPS`、trainer 配置 | 阶段二沿用同预算同超参，保证与 v0.1.0 可比 |

---

## 2. 目标与非目标

### 2.1 目标（可观察结果）

1. **一条命令启动真实引擎训练**：`uv run python experiments/run_protocol.py experiments/protocols/e4_real.yaml --shard 0/8`，中断后加 `--resume` 继续，已完成 run 自动跳过。
2. **真实引擎四方法对比**：3 场景 × 4 方法 × 3 训练种子 × 10 评估种子，主表同时给安全与效率指标，附 CI、显著性检验与效应量。
3. **MAPPO 修复证据**：状态归一化前后同协议、同样子对照，结论无论正负都留痕。
4. **泛化与保真度**：E7（跨密度/决策间隔/几何扰动）与 E8（FakeEngine↔BlueSky 轨迹误差 + sim-to-real 策略迁移）各产出一组可复现结果。
5. **单一来源报表**：所有表、图、论文数字由 `results/*.json` 经脚本生成，一致性校验失败即构建失败。

### 2.2 非目标

- 不新增算法（QMIX / SAC / MADDPG 等留待后续阶段）。
- 不改动作空间、观测特征、奖励默认值、PPO 超参（`hidden=[64,64]`、`epochs=10`、`minibatch=64`、`lr=2e-3`、`reward_scale=0.02`、`rollout=1024`）。
- 不做 GUI、扇区中心化、连续动作。
- 不重跑 E1/E2；E3 仅在并行改造后复测吞吐与加速比。

### 2.3 待确认的可选扩展（P1，不进 Tier B）

工作区中 `pyproject.toml` 已新增未提交的 `compare` extra（`bluesky-gym==0.2.0`、`stable-baselines3>=2.0`，`uv.lock` 已同步）。若要把它纳入正式对比，需先解决三件事，因此**默认列为 P1**：

| 问题 | 说明 | 需要的决策 |
| --- | --- | --- |
| 单智能体 vs 多智能体口径 | BlueSky-Gym 与 SB3 是单智能体范式；本平台是飞机中心化多智能体。需要定义公平对照方式（如"全局单控制器控制所有飞机"或"每机独立 SB3 策略 + 参数共享"） | 对照口径由谁定义、是否写进论文主表 |
| 评估口径统一 | 必须复用同一场景指纹、同一评估种子集、同一 `SafetyMonitor` 指标，否则不可比 | 是否接受为对照额外实现适配层 |
| 许可与依赖 | BlueSky-Gym 的许可与 BlueSky GPL-3.0 的兼容性需审查；SB3 引入额外依赖与版本锁定 | 是否接受新增依赖进入发布包 |

结论：阶段二先完成四方法（Random / Rule / IPPO / MAPPO）在真实引擎上的闭环；外部对比在口径确定后作为独立任务追加。

---

## 3. 关键设计决策（D11~D18）

### D11｜引擎口径：正式实验统一真实 BlueSky

- 协议中 `engine: bluesky` 是正式实验的**唯一**取值；`fake` 仅允许出现在单元测试与冒烟协议中。
- 协议校验拒绝 `engine: fake` 的协议写入 `results/` 正式目录（防止误把冒烟当结果）。
- v0.1.0 结果保留原目录与文件名，不覆盖；新结果使用新文件名（`e4_real.json` 等）。

### D12｜并行方式：run 级并行优先，轨迹级采样作为长 run 加速手段

- **主手段：run 级并行**。每个 run 独立子进程 + 独立 BlueSky 实例 + 独立结果目录，天然无 IPC、无共享状态、失败互不影响、续训简单。Tier B 的 36 个 run 在 8 进程下即可吃满多核。
- **次手段：轨迹级多进程采样**（改造 `ParallelRolloutSampler`）。仅在单个 run 预算很大（如 Merging 32768 步）时使用。worker 契约必须重设计：
  - 动作为**随机采样**（与 `select_actions` 一致），不得用 `argmax`；
  - 回传完整轨迹数组：`obs_own / obs_neighbors / obs_neighbor_mask / state / actions / logp / values / rewards / terminations / truncations / valid`；
  - 动作选择所需的 `logp`、`values` 由 worker 用主进程广播的 CPU 参数副本计算；
  - 主进程按时间顺序拼接各 worker 轨迹后**统一**计算 GAE（跨 worker 边界的 bootstrap 需显式处理：worker 末尾的 `V(s_next)` 必须回传）；
  - 每 worker 使用不同场景种子（`seed + worker_idx`），与评估种子不重叠。
- 验收要求：轨迹级采样与单进程采集在相同种子下的**统计等价性**（均值差在 CI 内），且吞吐加速比实测记录。

### D13｜设备：更新在 `--device`，采样与评估在 worker CPU

- `--device {cpu,cuda}` 只作用于 PPO 更新与评估时的前向；采样 worker 一律 CPU（避免多进程争用 GPU 与 CUDA 上下文复制开销）。
- 协议必须记录 `device`、torch 版本、CUDA 版本、GPU 型号；`run_meta` 扩展硬件字段。
- **必须实测并如实报告** GPU 与 CPU 的更新耗时对比；若 GPU 无收益，保留 `--device cpu` 为默认并在文档中写明原因。

### D14｜续训与 run 隔离

- 每个 run 一个子进程，产物目录 `results/runs/<exp>/<scenario>/<method>/seed<k>/`，内含 `config.json`（协议片段 + 展开配置）、`progress.json`（已完成 rollout 序号、累计步数、训练历史、状态）、`checkpoint.pt`（模型 + 优化器 + 归一化统计 + RNG 状态）、`train_history.json`、`eval.json`、`run.log`。
- 写入一律"临时文件 + 原子重命名"，避免中断产生半截文件。
- 状态机：`pending → running → checkpointed → evaluating → done`，异常分支 `failed → retry(≤2) → failed`；`--resume` 时 `done` 直接跳过、`failed` 按策略重试。
- 训练循环每 N 个 rollout 落一次 checkpoint；评估在训练结束后单独执行（评估不写 checkpoint）。

### D15｜实验协议声明式（YAML）

- 协议文件 `experiments/protocols/*.yaml` 声明：实验名、引擎、场景列表（含 `n_aircraft`）、方法列表、训练种子、评估种子、训练预算（按场景）、rollout 长度、训练器超参、设备、worker 数、评估种子隔离断言、产物根目录。
- 脚本只读协议，不再依赖散落的 CLI 默认值；CLI 仅允许覆盖 `--shard/--resume/--device/--workers/--out` 等运行参数，且覆盖项写入 `run_meta`。
- 协议文件与其 sha256 一起归档；`run_meta` 记录协议哈希，保证"结果 ↔ 协议"可追溯。
- 协议校验必须断言：**训练期场景种子**（`train_seed_offset + 训练种子 + rollout 序号`）与评估种子集合不相交；预算与超参为正；`engine` 合法；`n_aircraft ≤ id_pool_capacity`；`formal: true` 时 `engine` 必须是 `bluesky`。

### D16｜统计口径：两级聚合 + 配对检验 + 效应量

- **分析单元与聚合顺序**：先在每个训练种子内对 10 个评估种子取均值（run 级标量），再跨训练种子聚合。**禁止**把 3×10=30 个 episode 当作独立样本直接做检验（伪显著）。
- 报告量：跨训练种子的 `mean ± std`、`min/max`；跨评估种子的**配对 bootstrap 95% CI**（固定重采样种子，10k 次）。
- 方法间比较：按评估种子配对的 Wilcoxon 符号秩检验（n=10~30），多方法/多指标用 **Holm** 校正；同时给出效应量（均值差 + Cliff's delta 或 Cohen's d）。
- 3 个训练种子下 CI 功效有限，必须在文档中声明；Tier C（5 种子）用于正式投稿口径。
- 主表同时列安全类（碰撞数、LoS 数/率、最小间隔）与效率类（完成率、平均飞行时间、延误、episode return），不显著结果照报。

### D17｜MAPPO 集中式 Critic 状态归一化

- 对 `env.state()` 做逐维 `RunningMeanStd` 归一化后再送入 `CentralizedCritic`，输出 clip 到 `[-10, 10]`。
- 统计量只用**训练期**数据更新；随 checkpoint 保存；评估与推理时**冻结**。
- 归一化开关作为配置项（`critic_state_norm: true|false`），保证可做前后对照。
- 验收：同协议、同样子下，`mappo`（norm）与 `mappo`（baseline）对照；若未改善，如实记录负结果（负结果也是证据）。

### D18｜泛化实验的状态维度规则

- 密度维度（改变 `n_aircraft`）会改变 `state()` 维度 → MAPPO Critic 输入维度不匹配。
- 规则：**密度泛化主表只报 IPPO / Rule / Random**；MAPPO 的密度泛化单列，并显式标注 `state_dim_mismatch` 与处理方式（按训练维度 padding/截断），不与主表混排。
- 决策间隔维度不改变 `state()` 维度（N 不变），四方法均可报；但 episode 步数与奖励累计会变化，须标注"跨决策间隔不可直接比较回报绝对值"。

---

## 4. 目标架构与目录

### 4.1 模块改动清单（设计级，本轮不实现）

| 模块 | 动作 | 说明 |
| --- | --- | --- |
| `experiments/protocols/*.yaml` | 新增 | 实验协议（e4_real / e7_generalization / e8_fidelity / smoke） |
| `experiments/run_protocol.py` | 新增 | 协议加载校验 → run 计划 → 分片调度 → 续训 |
| `experiments/stats.py` | 新增 | 两级聚合、bootstrap CI、配对检验、Holm、效应量 |
| `experiments/report.py` | 新增 | 生成 `results/tables/*.md/*.csv` 与 `figures/*.png`，并做一致性校验 |
| `experiments/e4_marl.py` / `e5_ablation.py` | 改造 | 迁移到协议驱动；保留旧 CLI 作为兼容入口（`--full` 行为不变） |
| `src/.../marl/ppo.py` | 扩展 | `device` 贯通、checkpoint 含归一化统计与 RNG、续训入口、评估前向设备策略 |
| `src/.../marl/state_norm.py` | 新增 | `RunningMeanStd`（更新/冻结/序列化） |
| `src/.../wrappers/multiprocess.py` | 重构 | 轨迹级 worker 契约（D12）；保留旧摘要接口并标记为"仅评估用" |
| `src/.../evaluation/run_meta.py` | 扩展 | 协议哈希、硬件信息（GPU/torch/CUDA/核数）、shard 信息 |
| `mise.toml` | 扩展 | `exp:real`、`exp:stats`、`exp:report`、`exp:smoke` 任务 |

### 4.2 结果目录结构（目标）

```text
results/
  protocols/
    e4_real.yaml            # 协议原文
    e4_real.yaml.sha256     # 协议哈希
  runs/
    e4_real/<scenario>/<method>/seed<k>/
      config.json  progress.json  checkpoint.pt
      train_history.json  eval.json  run.log
  e4_real.json              # 汇总（runs 列表 + config + 协议哈希）
  e4_real_run_meta.json
  e7_generalization.json    e8_fidelity.json
  tables/                   # stats.py / report.py 产物（md + csv）
  e1_compliance.json  e2_fidelity.json  e3_perf.json  e4_marl.json  e5_ablation.json   # v0.1.0 保留不动
figures/                    # 全部由 report.py 生成
```

### 4.3 目标命令面

```bash
uv run python experiments/run_protocol.py experiments/protocols/smoke.yaml          # 冒烟（fake，分钟级）
uv run python experiments/run_protocol.py experiments/protocols/e4_real.yaml --shard 0/8
uv run python experiments/run_protocol.py experiments/protocols/e4_real.yaml --resume
uv run python experiments/stats.py results/e4_real.json --out results/tables
uv run python experiments/report.py                                                 # 表 + 图 + 一致性校验
mise run exp:smoke && mise run exp:real && mise run exp:stats && mise run exp:report
```

---

## 5. 实验协议（真实引擎，冻结）

### 5.1 矩阵（Tier B，推荐正式口径）

| 项 | 取值 |
| --- | --- |
| 引擎 | `bluesky`（真实） |
| 场景 | crossing（4 架）、merging（4 架）、dense（10 架） |
| 方法 | random、rule、ippo、mappo（+ mappo-norm 对照，仅 D17 前后对照用） |
| 训练种子 | `0,1,2` |
| 训练场景种子 | `1000 + 训练种子 + rollout 序号`（与评估种子不重叠） |
| 评估种子 | 固定 `0..9`（10 个） |
| 训练预算 | crossing 16384、merging 32768、dense 16384 env steps |
| rollout | 1024 步/次 |
| 训练器超参 | `hidden=[64,64]`、`epochs=10`、`minibatch=64`、`lr=2e-3`、`reward_scale=0.02` |
| 设备 | `--device cuda`（同时记录 CPU 对照） |

### 5.2 预算与墙钟估算

假设：单进程 3.0 env steps/s（E3 实测 2.9~3.5）；评估 episode 平均 200 步（上限 240 = `max_episode_time 1200 s / decision_interval 5 s`）；并行效率 0.9；不含 PPO 更新与 IPC 开销（估 +10~20%）。**所有数字需在 M8/M9 实测后校正。**

| 档位 | 范围 | 训练 steps | 评估 steps | 合计 | 单进程 | 4 进程 | 8 进程 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tier A（冒烟/最小可发表） | crossing × {ippo,mappo} × 2 种子 × 5 评估种子，预算 8192 | 32,768 | 4,000 | 36,768 | ~3.4 h | ~1.0 h | ~0.6 h |
| **Tier B（推荐）** | 3 场景 × 4 方法 × 3 种子 × 10 评估种子 | 393,216 | 72,000 | 465,216 | ~43 h | ~12 h | ~6~8 h |
| Tier C（投稿口径） | 3 场景 × 4 方法 × 5 种子 × 20 评估种子 | 655,360 | 240,000 | 895,360 | ~83 h | ~23 h | ~11~13 h |

单 run 耗时（Tier B）：crossing/dense 训练 ~1.5 h、merging ~3.0 h、每 run 评估 ~0.2 h。

### 5.3 E7 泛化实验

| 维度 | 取值 | 适用方法 | 备注 |
| --- | --- | --- | --- |
| 未见评估种子 | `10..19`（训练/调参均未使用） | 四方法 | 与主表评估种子分离 |
| 交通密度 | `n_aircraft ∈ {2,4,6,8,12}` | IPPO / Rule / Random（主表）；MAPPO 单列 | D18 状态维度规则 |
| 决策间隔 | `{1,5,10} s` | 四方法 | 回报绝对值不可跨间隔直接比较 |
| 几何扰动 | 场景 `randomize` 强度 / 进入时间抖动 | 四方法 | 需在协议中固定扰动幅度 |
| 邻机数 K | `{1,3,5,10}`（可选） | IPPO / Rule | 观测维度随 K 变化，需重建网络 |

产出：各维度相对训练配置的**退化百分比**表 + 热力图；结论明确"哪些维度策略可泛化、哪些不可"。

### 5.4 E8 保真度与 sim-to-real

| 子实验 | 设计 | 指标 |
| --- | --- | --- |
| E8-a 轨迹对照 | 同一 `ScenarioInstance`（指纹相同）+ 同一动作序列（`Recorder.action_log` 重放），分别用 FakeEngine 与 BlueSky 推进 | 位置/高度/速度/航向的逐步误差：RMSE 与最大误差随时间；3 场景 × 3 决策间隔 |
| E8-b 奖励/终止一致性 | 同一轨迹下比较两引擎的 `reward_terms` 与终止原因 | 分项奖励相关系数、终止原因一致率 |
| E8-c sim-to-real | FakeEngine 训练策略 → 真实引擎评估；真实引擎训练策略 → 真实引擎评估 | 完成率/LoS/回报的迁移落差，量化 v0.1.0 结论的可迁移性 |

E8-c 是回应"v0.1.0 结论建立在 FakeEngine 上"质疑的关键证据，优先级高于 E8-b。

### 5.5 统计与报表规范

- 主结果表：行=（场景，方法），列=安全类 + 效率类 + 训练耗时；单元格为 `mean ± std`（跨训练种子）+ 配对 bootstrap CI。
- 显著性表：方法两两比较的 p 值（Holm 校正后）+ 效应量；不显著标注 `n.s.`。
- 学习曲线：按（场景，方法）聚合多种子，绘制均值 ± CI 带。
- 一致性校验：`report.py` 重新从 `results/*.json` 计算表内每个数字，与生成的表逐格比对，不一致即失败退出。
- 论文数字只允许来自 `results/tables/*`，禁止手填。

---

## 6. 里程碑（M8~M12）

### M8｜训练基建（协议 + 设备 + 续训 + 隔离）

- **目标**：真实引擎训练可启动、可中断续跑、产物自解释。
- **交付物**：协议 YAML 与校验、`run_protocol.py`、`--device` 贯通、checkpoint/progress 落盘、run 子进程隔离、`run_meta` 扩展（协议哈希 + 硬件）。
- **验收证据**：冒烟协议（fake）跑通并产出完整 run 目录；真实引擎 1 个 run（crossing/ippo/seed0，2048 步）跑通；人为 kill 后 `--resume` 续跑，最终 `train_history` 步数连续且与不中断版本一致（差异仅来自 RNG 状态策略，需在文档中声明）；`run_meta` 含协议哈希与 GPU 信息。
- **风险**：续训一致性（RNG、GAE、优化器状态）；BlueSky 长跑内存增长。
- **可裁剪**：分片调度（可先单进程串行，分片留到 M11）。

### M9｜轨迹级多进程采样

- **目标**：单 run 内部并行采样，吞吐可测可控。
- **交付物**：轨迹级 worker 契约、参数广播、轨迹拼接与统一 GAE、与单进程采集的等价性测试、加速比实测记录（`docs/perf_baseline.md` 追加）。
- **验收证据**：`n_workers=1/2/4/8` 吞吐与加速比表；与单进程采集在相同种子下的统计等价性（均值差在 CI 内）；worker 异常退出时主进程可恢复并重试该分片。
- **风险**：跨 worker 边界的 bootstrap 处理错误导致优势估计偏差；IPC 序列化开销吃掉加速比。
- **可裁剪**：若 run 级并行已满足墙钟预算，本里程碑可降级为"仅实现 + 等价性测试"，不作为正式结果路径。

### M10｜MAPPO 状态归一化与复验

- **目标**：消除集中式 Critic 输入未归一化导致的收敛劣势。
- **交付物**：`RunningMeanStd`、checkpoint 序列化、评估冻结、norm 开关、修复前后对照结果。
- **验收证据**：同协议同样子下 mappo vs mappo-norm 在 merging/dense 的回报与完成率对照（含 CI 与效应量）；无论正负均写入 `docs/experiment_log.md` 与 `docs/decisions.md`。
- **风险**：归一化引入新的不稳定（统计量漂移、极端值）。
- **可裁剪**：无（用户明确要求修复 MAPPO）。

### M11｜真实引擎正式基准 + 泛化 + 保真度

- **目标**：产出 Tier B 主结果、E7、E8。
- **交付物**：`results/e4_real.json`、`results/e7_generalization.json`、`results/e8_fidelity.json`、各 run 目录与 checkpoint。
- **验收证据**：36 个 run 全部 `done`；协议哈希与 `run_meta` 齐备；E7/E8 按 5.3/5.4 完整覆盖；随机抽查 2 个 run 用 `Replayer` 重放，轨迹与记录一致。
- **风险**：真实引擎不收敛或收敛慢于 FakeEngine（R14）；墙钟超预算（R11）。
- **可裁剪**：先跑 Tier A 验证链路，再升 Tier B；E7 的 K 维度可裁剪。

### M12｜统计报表、文档与 v0.2.0 发布

- **目标**：结论可辩护、文档自洽、可发布。
- **交付物**：`stats.py`/`report.py` 产物、`docs/experiment_log.md` 与 `docs/reproducibility.md` 刷新、论文结果章节更新、`quality-document.md` 评级更新、v0.2.0 tag + Release + Zenodo。
- **验收证据**：一致性校验通过；`mise run verify` 与 `uv run pytest tests -q` 全绿；论文 missing_chars=0；发布校验四项 PASS。
- **风险**：论文数字与结果不一致（R18）。
- **可裁剪**：Zenodo 归档可延后到投稿前。

---

## 7. 任务分解与 `feature_list.json` 映射

阶段二共 **30 个任务**（优先级 57~86，状态全部 `not_started`），按执行顺序排列；每轮会话只做一个任务。

| ID | 优先级 | 里程碑 | 标题 | DoD（可观察结果） |
| --- | --- | --- | --- | --- |
| `train-001` | 57 | M8 | 实验协议 YAML 与校验 | 非法协议被拒绝并给出原因；合法协议产出协议哈希 |
| `train-002` | 58 | M8 | 训练入口参数化与设备支持 | `--engine/--device/--protocol` 生效；`e4/e5` 迁移后旧 CLI 行为不变 |
| `train-006` | 59 | M8 | 运行元数据与硬件指纹扩展 | `run_meta` 含协议哈希、种子、shard 与硬件指纹；缺字段拒绝汇总 |
| `train-003` | 60 | M8 | checkpoint、断点续训与 run 隔离 | 中断后 `--resume` 续跑；`done` 跳过；失败重试；产物目录完整 |
| `train-007` | 61 | M8 | 冒烟协议与端到端冒烟任务 | `mise run exp:smoke` 分钟级跑通全链路，不污染正式结果 |
| `train-009` | 62 | M8 | 真实引擎确定性核验 | 同种子可复现程度有量化结论并写入 `docs/reproducibility.md` |
| `marl-006` | 63 | M10 | 训练数值护栏与异常熔断 | nan/inf 或发散时 run 标记 `failed` 并保留现场，不进入汇总 |
| `marl-005` | 64 | M10 | MAPPO 状态归一化与前后对照 | norm 开关可用；统计量随 checkpoint 保存并在评估冻结；对照结果留痕 |
| `marl-007` | 65 | M10 | 评估路径与训练路径一致性 | 掩码语义一致；同一 checkpoint 两次评估一致；跨设备差异在容差内 |
| `train-005` | 66 | M9 | run 级分片调度与并发控制 | `--shard i/n` 不重不漏；并发受控；分片与串行结果集合一致 |
| `train-004` | 67 | M9 | 轨迹级多进程采样 | worker 回传完整轨迹并随机采样；与单进程统计等价；加速比实测 |
| `train-008` | 68 | M9 | 长跑稳健性与资源守护 | 超时/崩溃/内存增长可检测与处置；重试有上限；日志分文件 |
| `exp-009` | 69 | M11 | Tier A 真实引擎链路验证 | crossing × 2 方法 × 2 种子 × 5 评估种子全链路跑通 |
| `exp-010` | 70 | M11 | E3 吞吐与并行加速比复测 | N 与 worker 数的吞吐/延迟/加速比实测并更新 `docs/perf_baseline.md` |
| `exp-006` | 71 | M11 | 真实引擎 E4 正式基准（Tier B） | 36 个 run 全部 `done` 并汇总，不覆盖 v0.1.0 结果 |
| `exp-008` | 72 | M11 | 保真度 E8-a/b 轨迹与奖励一致性 | 3 场景 × 3 决策间隔的轨迹误差 + 奖励/终止一致率 + 归因 |
| `exp-011` | 73 | M11 | 保真度 E8-c sim-to-real 迁移 | FakeEngine 训练策略 vs 真实引擎训练策略的迁移落差（含 CI） |
| `exp-007` | 74 | M11 | 泛化实验 E7 | 跨种子/密度/决策间隔/几何扰动的退化表与热力图 |
| `exp-012` | 75 | M11（可选 P2） | 真实引擎消融复现 | 奖励 λ 与决策间隔两维度在真实引擎复现并与 FakeEngine 口径对照 |
| `stats-002` | 76 | M12 | 结果完整性与协议一致性校验器 | run 数量/状态/预算/协议哈希核对，缺失即拒绝出报表 |
| `stats-001` | 77 | M12 | 统计检验与汇总报表 | 两级聚合、CI、配对检验 + Holm、效应量；表与 JSON 逐格一致 |
| `stats-003` | 78 | M12 | 图表脚本化与论文图表同步 | 学习曲线/散点/热力图/吞吐图全部脚本生成并与 `paper:build` 联动 |
| `stats-004` | 79 | M12 | 报表与论文数字一致性校验 | 正文数字可追溯到 `results/tables`，不一致即构建失败 |
| `docs-004` | 80 | M12 | Windows + CUDA + RTX 5060 部署手册 | 新机器按手册完成安装、CUDA 验证与首次训练 |
| `docs-005` | 81 | M12 | 建模与设计文档回写 | 详细设计 §9 约束与实现一致；D11~D18 落地与偏差入 `docs/decisions.md` |
| `docs-003` | 82 | M12 | 实验运行手册与文档刷新 | 运行手册 + experiment_log/reproducibility/quality-document/session-handoff 刷新；状态一致性核对 |
| `paper-002` | 83 | M12 | 论文实验章节按真实引擎结果重写 | E4/E7/E8 进正文；数字来自 `results/tables`；Threats to Validity 更新 |
| `paper-003` | 84 | M12 | 论文复现清单与附录更新 | 附录含协议哈希、命令、种子表、硬件与版本 |
| `release-003` | 85 | M12 | 发布前干净状态检查与自评 | `clean-state-checklist` 与 `evaluator-rubric` 通过；v0.1.0 未被改动 |
| `release-002` | 86 | M12 | v0.2.0 发布与归档 | tag/Release/Zenodo DOI；论文数字与 `results/tables` 一致 |

**依赖主干**：`train-001 → train-002 → train-006 → train-003 → train-007 / train-009`；`marl-006 / marl-005` 依赖 `train-002`；`marl-007` 依赖 `train-003 + marl-005`；`train-005 / train-004` 依赖 `train-003`；`train-008` 依赖 `train-004 + train-005`；`exp-009` 依赖 `train-007 + marl-005 + marl-007`；`exp-006` 依赖 `exp-009 + train-005 + train-008 + marl-007`；`exp-008` 依赖 `exp-009`；`exp-011` 依赖 `exp-006 + exp-008`；`exp-007 / exp-012` 依赖 `exp-006`；`stats-002` 依赖 `train-006 + exp-006`；`stats-001` 依赖 `exp-006`；`stats-003 → stats-004`；`docs-004` 依赖 `train-002`；`docs-005` 依赖 `exp-006`；`docs-003` 依赖 `stats-001 + docs-004`；`paper-002` 依赖 `stats-001 + exp-006/007/008/011`；`paper-003` 依赖 `paper-002`；`release-003` 依赖 `docs-003`；`release-002` 依赖 `release-003 + paper-003`。

**关键路径**：`train-001 → train-002 → train-006 → train-003 → marl-005 → marl-007 → exp-009 → exp-006 → stats-001 → stats-003 → stats-004 → docs-003 → release-003 → release-002`。

---

## 8. 风险登记表

| # | 风险 | 概率 | 影响 | 缓解措施 | 触发信号 |
| --- | --- | --- | --- | --- | --- |
| R11 | 真实引擎吞吐不足，Tier B 超预算 | 中高 | 高 | run 级并行；Tier A→B 递进；续训；必要时减种子并声明 | M8 实测单 run 耗时 > 估算 1.5 倍 |
| R12 | 长跑 worker 崩溃或内存增长 | 中 | 高 | run 子进程隔离；定期重启 worker；单 run 步数上限；失败重试 | `run.log` 出现异常退出或内存单调上升 |
| R13 | GPU 无收益甚至更慢 | 高 | 低 | 实测 CPU/GPU 更新耗时并如实报告；默认 `--device cpu` | 更新耗时 GPU ≥ CPU |
| R14 | 真实引擎上不收敛或收敛显著慢于 FakeEngine | 中 | 高 | 协议冻结 + 允许**一次性**受控超参修订并留痕；先 Tier A 验证；必要时报告负结果 | 回报长期低于 Rule-based |
| R15 | 状态归一化引入新不稳定 | 中 | 中 | 前后对照；统计量冻结；clip；多种子 | norm 版本方差显著变大 |
| R16 | 训练/评估种子泄漏导致结论虚高 | 低 | 高 | 协议校验断言种子不相交；`run_meta` 记录全部种子 | 校验失败或人工复核发现重叠 |
| R17 | 3 训练种子统计功效不足 | 高 | 中 | 配对 bootstrap + 效应量；Tier C 提升；文档声明功效限制 | CI 跨越 0 但效应量中等 |
| R18 | 论文/文档数字与结果不一致 | 中 | 高 | `report.py` 一致性校验；表格单一来源 | 校验失败 |
| R19 | 覆盖 v0.1.0 证据 | 低 | 中 | 新结果使用新文件名与 `runs/` 目录；旧结果只读 | 目录出现同名覆盖 |

---

## 9. 验证与证据规范

**每轮会话必须跑**：

```bash
mise run init                       # 标准启动路径
mise run verify                     # ruff + mypy + unit + api
uv run pytest tests -q              # 全量（含真实 BlueSky 集成）
java -jar <plantuml.jar> -checkonly docs/modeling/**/*.puml   # 建模语法校验
```

**阶段二新增测试（设计清单）**：

| 领域 | 必测用例 |
| --- | --- |
| 协议 | 缺字段/非法值被拒绝；训练与评估种子重叠被拒绝；`engine: fake` 不得写入正式结果目录；协议哈希稳定 |
| 续训 | 中断后 resume 的步数连续；checkpoint 加载后评估结果与不中断一致；`done` run 被跳过；原子写不产生半截文件 |
| 轨迹级采样 | worker 回传数组形状与 dtype 正确；随机采样（非 argmax）；跨 worker 边界 GAE 正确；`n_workers=1` 与单进程等价 |
| 状态归一化 | 统计量更新/冻结/序列化；clip 生效；评估使用冻结统计量；无 nan/inf |
| 统计 | 两级聚合顺序正确；bootstrap CI 可复现（固定种子）；配对检验与 Holm 校正正确；效应量方向正确 |
| 报表 | 表内数字与 JSON 逐格一致；缺 run 时报错而非静默跳过 |

**证据位置**：结果 JSON + `runs/` 目录 + `run_meta`（协议哈希/硬件/git commit）+ `results/tables/*` + `figures/*` + `run.log`；结论写入 `docs/experiment_log.md` 与 `feature_list.json` 的 `evidence`。

---

## 10. 本轮文档与 UML 清单

**计划**：`docs/plans/2026-12-21-real-engine-validation-plan.md`（本文件）

**UML（12 张，均已通过 PlantUML `checkonly`）**：

| 图 | 文件 | 内容 |
| --- | --- | --- |
| 34 | `01_requirements/34_use_case_experiment_operator.puml` | 实验操作者/评审者用例 |
| 35 | `01_requirements/35_activity_real_engine_training.puml` | 真实引擎训练活动（含续训与分片） |
| 36 | `01_requirements/36_activity_statistical_report.puml` | 统计与报表活动 |
| 37 | `01_requirements/37_state_run_lifecycle.puml` | run 生命周期状态机 |
| 38 | `01_requirements/38_sequence_parallel_rollout.puml` | 轨迹级并行采样时序 |
| 39 | `02_architecture/39_component_experiment_pipeline.puml` | 实验流水线组件图 |
| 40 | `02_architecture/40_deployment_experiment_host.puml` | 实验主机部署图（CPU 多进程 + GPU 更新） |
| 41 | `03_detailed_design/41_design_class_experiment_runner.puml` | 协议/编排/续训设计类 |
| 42 | `03_detailed_design/42_design_class_parallel_sampler.puml` | 轨迹级采样器设计类 |
| 43 | `03_detailed_design/43_design_class_stats_report.puml` | 统计与报表设计类 |
| 44 | `03_detailed_design/44_algorithm_checkpoint_resume.puml` | 断点续训算法 |
| 45 | `03_detailed_design/45_algorithm_mappo_state_norm.puml` | MAPPO 状态归一化算法 |

**任务登记**：`feature_list.json` 新增 30 项 `not_started`（优先级 57~86）：`train-001~009`、`marl-005~007`、`exp-006~012`、`stats-001~004`、`docs-003~005`、`paper-002~003`、`release-002~003`。完整 DoD 与依赖见 §7；每项含 `verification` 清单与空 `evidence`（实现后回填）。

**进度记录**：`claude-progress.md` 追加 Session 006。

---

## 11. 下一轮会话的第一步

1. 读 `claude-progress.md` 与本计划 §7。
2. 选定 `train-001`（协议 YAML 与校验）——它是所有后续任务的入口，且不改动现有行为。
3. 先写测试（协议校验的拒绝用例），再实现，再跑 `mise run verify`。
4. 完成标准见 §7 DoD；证据写入 `feature_list.json` 的 `evidence` 与 `claude-progress.md`。

---

## 12. 遗留一致性问题（纳入 `docs-003`）

1. **`release-001` 仍为 `in_progress`**：本地发布物齐备（tag `v0.1.0` 指向 `391cfce`、`scripts/publish_github.py`、`scripts/zenodo_release.py`、`scripts/verify_release.py`、论文 `paper/cas-dc/main.pdf`），但仓库内**没有**外部发布记录（无 `results/zenodo_release.json`、无 `docs/zenodo_doi.txt`，`claude-progress.md` 仅记录到 Session 004）。blocker 是外部发布命令被工具层安全策略拦截，需用户在终端执行 `mise run release:github` 与 `ZENODO_TOKEN=... mise run release:zenodo`，再跑 `mise run release:verify` 收尾。
2. **`AGENTS.md` 目录说明笔误**：新增段落写的是 `docs/plan`，实际目录为 `docs/plans`。
3. **`pyproject.toml` 新增 `compare` extra 尚未纳入范围**：`bluesky-gym==0.2.0` 与 `stable-baselines3>=2.0` 已写入依赖并同步 `uv.lock`，但阶段二范围未包含（见 §2.3），需用户确认是否作为正式对比维度。
4. **`session-handoff.md` 过期**：仍描述"论文仍为 Markdown 初稿"，与现状（cas-dc LaTeX/PDF 已完成）不一致。
5. **`quality-document.md` 的 MARL 行**仍按 FakeEngine 口径描述，阶段二完成后需按真实引擎结果重评。

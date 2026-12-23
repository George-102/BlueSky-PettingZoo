# BlueSky-PettingZoo 决策记录（D1~D25 与探针修订）

> 本文件记录实施计划 §3 的决策、M0 探针结论与后续修订。任何对 D1~D10、D19~D24 的改动都必须在此留痕。

## 0. 前置决策

| 编号 | 决策 | 结论 | 依据 |
| --- | --- | --- | --- |
| L1 | 许可证 | 项目采用 **GPL-3.0-or-later**，根目录 `LICENSE` 为 GPL-3.0 全文 | BlueSky 为 GPL-3.0；平台直接 `import bluesky`，分发时需保持兼容。计划 §2.3 第 6 项与 §13 第 1 项 |
| T1 | 命令入口与依赖锁定 | `mise` 为唯一命令入口（`mise run init/verify/test:*`），内部调用 `uv` 完成依赖解析与锁定（`uv.lock`） | `AGENTS.md` 要求 mise 管理依赖与自动化；实施计划 §9 要求 uv 锁定依赖，二者通过 mise 任务封装兼容 |
| V1 | BlueSky 版本 | 锁定 `bluesky-simulator==1.1.1` | M0 探针实测可用；FR-009 降级为单一锁定版本 + 契约测试 |

## 1. D1~D10 决策与状态

| 编号 | 决策 | 状态 | 说明 |
| --- | --- | --- | --- |
| D1 | BlueSky 集成方式：进程内单实例 + 进程级并行 | 已由探针确认 | 见 §2.1：BlueSky 的 `traf`/`sim`/`stack` 为模块级全局单例，同进程两个实例共享同一 `bs.traf`，因此适配层用 `EngineLifecycle` 强制单进程单实例，重复创建第二个适配器实例直接报错；并行通过 `multiprocessing` 每进程一个实例实现 |
| D2 | 时间语义：多速率同步，指令在决策边界统一生效 | 已由探针确认 | `bs.sim.step()` 每次推进 `simtime._clock.dt`；通过 `bluesky.core.simtime.setdt(dt_sim)` 设定步长；`decision_interval / dt_sim` 非整数时 `SimClock.validate()` 抛 `ValueError`；`env.sim_time == step_count * decision_interval` 断言 |
| D3 | 动态 Agent 与 `possible_agents`：ID 池 + 双模式封装 | 保留 | 严格模式 `agents` 动态变化；`SlotModeWrapper` 令 `agents == possible_agents`。`step()` 返回键集合 = 本步行动 Agent ∪ 本步新激活 Agent（与 `parallel_api_test` 的 `live_agents` 一致） |
| D4 | 观测空间：固定维度 Dict + K 近邻 + Mask | 保留 | `own` 13 维、`neighbors` `(K, 11)`、`neighbor_mask` `(K,)`；排除自身/非活动/超范围邻机；`env.state()` 不进入观测 |
| D5 | 动作空间：`MultiDiscrete([5,3,3])` 增量式 | 保留并细化 | 增量单位：航向度、速度 m/s、垂直速度 m/s（SI）；`action_mask` 为按维度 `int8` 三元组，可直接传入 `MultiDiscrete.sample(mask=...)`；本步返回掩码基于 `S_next` |
| D6 | 奖励：可解释分项 + 可配权重 + 混合共享 | 保留并细化 | 碰撞惩罚只在 `SafetyTerm` 计一次；`ManeuverTerm` 需要 `actions` 入参；`EfficiencyTerm` 含延误增量与 `xtrack_error` |
| D7 | 终止与截断 | 保留 | `termination` 与 `truncation` 互斥，终止优先；`judge` 接收 `activated_at` 判定 `task_timeout` |
| D8 | 场景与随机性：YAML 配置 + 生成器 | 保留并细化 | `seed` 写入 `ScenarioSpec`；生成器用 `default_rng(spec.seed)`；指纹覆盖规格与生成航班；场景校验要求无活动空窗 |
| D9 | 训练框架：自研轻量 IPPO / MAPPO | 保留 | PyTorch 参数共享 Actor；IPPO 局部价值头，MAPPO 集中式 Critic 使用 `env.state()`；`RolloutBuffer` 区分 `terminations`/`truncations` 并支持 `valid` 掩码 |
| D10 | 记录、评估与导出 | 保留 | `Recorder` 默认关闭、经 `EventBus` 订阅；JSONL + NPZ；每次运行产出 `run_meta.json`；安全评价独立于奖励 |

## 2. M0 探针结论（bluesky-simulator 1.1.1）

### 2.1 初始化、重置与全局单例

- 无界面初始化：`import bluesky as bs; bs.init(mode='sim', detached=True)`。初始化后 `bs.traf`、`bs.sim`、`bs.stack`、`bs.ref`、`bs.navdb` 为模块级对象。
- 重置：`bs.sim.reset()` 清空交通、仿真时间归零、`simtime` 归零、`bs.traf.reset()`，状态回到 `bs.INIT`；重置后 `simdt` 回到 `settings.simdt`（默认 0.05 s），需重新 `simtime.setdt(dt)`。
- 同进程内不存在两个独立引擎实例：第二次 `bs.init()` 会重建并覆盖全局对象，两个适配器对象共享 `bs.traf`。**结论：D1 单进程单实例约束成立**。

### 2.2 时间推进

- `bs.sim.step()` 推进一个 `simtime._clock.dt`；首次在 `bs.INIT` 且 `ntraf > 0` 时自动切入 `bs.OP` 并推进。
- 设置步长：`from bluesky.core import simtime; simtime.setdt(dt)`，并同步 `bs.sim.simdt = dt`。
- `bs.sim.step(dt_increment)` 的参数是实时补偿时间，不是步长；禁止用它改步长。

### 2.3 飞机创建与状态

- 创建：`bs.traf.cre(acid, actype, aclat, aclon, achdg, acalt, acspd)`；`acalt` 单位 m，`acspd` 为 CAS（kts），内部换算为 TAS/GS（m/s）。
- 状态数组：`lat`/`lon`（deg）、`alt`（m）、`hdg`/`trk`（deg）、`tas`/`gs`（m/s）、`vs`（m/s，上升为正）、`selspd`（CAS kts）、`selalt`（m）、`selvs`（m/s）、`swlnav`/`swvnav`（bool）。
- 删除：`bs.traf.delete(idx)`。

### 2.4 指令

- 航向：`bs.traf.ap.selhdgcmd(idx, hdg_deg)`（置 `swlnav=False`，按转弯率逐步转向）。
- 速度：`bs.traf.ap.selspdcmd(idx, cas_kts)`（CAS 单位 kts；置 `swvnavspd=False`）。
- 高度/垂直：`bs.traf.ap.selaltcmd(idx, alt_m, vspd_mps)` 或 `selvspdcmd(idx, vspd_mps)`。垂直速度方向由目标高度与当前高度之差决定，`selvs` 只提供速率大小；因此目标垂直速度需通过设置高于/低于当前高度的 `selalt` 实现，保持平飞时令 `selalt = 当前 alt` 且 `selvs = 0`。
- 重置后 `bs.sim.reset()` 会清空所有飞机与指令状态。

### 2.5 事件

- BlueSky 不直接提供“离场/任务完成/碰撞”事件流；由适配层在 `advance(dt)` 后基于位置、航点到达与碰撞阈值合成 `AircraftLeft`、`TaskCompleted`、`CollisionDetected`。`AircraftEntered` 由环境按场景进入计划创建飞机时产生。

### 2.6 已知限制

- `RTree` 未安装时 `areafilter` 的相交与最近查询不可用（不影响本平台核心功能）。
- BADA 性能模型未随包提供，默认使用 OpenAP/legacy 模型；性能边界由平台配置 `PerformanceLimits` 统一约束。

## 3. 修订记录

- 2026-12-20：M0 探针完成，D1/D2 确认；许可证采用 GPL-3.0-or-later；工具链采用 mise 任务封装 uv。
- 2026-12-20（MARL 调优）：
  - 修复 `RolloutBuffer.compute_gae`：termination 必须截断优势反向传播，否则下一 episode 的 GAE 会污染前一 episode 的终止步。
  - 奖励默认尺度重平衡：`safety.alpha 1.0→0.05`、`efficiency.scale_delay 60→300`、`scale_xtrack 5000→100000`、`progress.d_max 100000→20000`。原默认下效率项（横向偏离）约占总回报 90%，任务完成（+r_goal）相对每步惩罚可忽略，最优策略退化为原地盘旋。
  - `PPOTrainer` 增加 `reward_scale`（默认 0.02）：训练时缩放奖励以稳定价值回归；评估仍用未缩放的环境奖励。
  - `run_training` 每次 rollout 递增场景种子；E4 训练种子偏移 1000（与评估种子 0..19 不重叠），超参 `epochs=10, minibatch=64, lr=2e-3, rollout=1024, steps=16384`。
- 2026-12-21（阶段二 train-009）：新增 D19（真实引擎确定性结论），见 §4。

## 4. 阶段二修订（2026-12-21）

| 编号 | 决策 | 结论 | 依据与适用范围 |
| --- | --- | --- | --- |
| D11 | 正式实验统一真实 BlueSky 引擎 | 已落地并记录偏差：`formal=true` 强制 `engine=bluesky`；FakeEngine 仅用于单测/冒烟及显式声明 `formal=false` 的对照实验（E8-c A 组、exp-012 fake 组） | `config/protocol.py` 强制 `formal ⇒ engine=bluesky`；`e4_real.json` 与 v0.1.0 `e4_marl.json` 分离不覆盖。**偏差**：计划“拒绝 fake 协议写入 `results/` 路径字符串”未硬编码实现，因 `formal=false` 的正式对照实验（如 `results/exp012_fake/`）合法需要写入 `results/` 子目录，实际通过 `formal` 标志 + 独立 `out_root` + 独立文件名隔离 |
| D12 | 并行以 run 级为主、轨迹级为辅 | 已落地：run 子进程隔离 + 分片；轨迹级采样实现但正式路径不用 | `runner.run_protocol` 每 run 独立 spawn 子进程 + `--shard i/n`；Tier A 实测 2 workers 12m32s 跑完 4 runs；exp-010 真实引擎加速比复测为负，与 D12 一致 |
| D13 | 更新在 `--device`、采样/评估在 CPU | 已落地：device 贯通 PPO 更新与评估前向；本机无 CUDA 如实记录 | `runner.ensure_device_available` 启动前检查；`run_meta.hardware` 记录 device/torch/cuda/gpu；`docs/perf_baseline.md` 记录 CPU 更新耗时与 GPU 预期无收益，实测待 CUDA 机器 |
| D14 | checkpoint、续训与 run 隔离 | 已落地：6 文件 run 目录 + 原子写 + 状态机 + 子进程隔离；补充缺 checkpoint 重训规则 | `experiment/run_store.py` 原子写 + checkpoint（含 RNG）；`--resume` 仅在 `status=done` 且 `checkpoint.pt` 存在时跳过（`runner.py` 修复），done 但 `*.pt` 缺失时从 0 重训重建 checkpoint（应对跨机器结果回传不含 `*.pt` 的情况），失败重试、超限 abandoned |
| D15 | 实验协议声明式（YAML） | 已落地：协议哈希、种子隔离断言、formal 约束 | `config/protocol.py` 校验未知字段/非法值/种子重叠/容量；内容 sha256 与 YAML 排版无关；`run_meta.protocol.sha256` 可追溯 |
| D16 | 两级聚合 + 配对检验 + 效应量 | 已落地并收紧（stats-001）：`pairing_unit=train_seed` 的 stage1 均值配对，效应量与方向完整 | `experiments/stats.py` + `report.py`：先对每个训练种子内评估种子取均值（stage1），再跨训练种子聚合与配对（`n_pairs=训练种子数=3`），**不把 3×10=30 个 episode 当独立样本**。固定种子配对 bootstrap 95% CI、Wilcoxon+Holm、Cliff's delta、Cohen's dz、方向调整差与 `favors` 全部输出，不显著照报。计划原文“按评估种子配对 Wilcoxon（n=10~30）”若跨训练种子池化 30 个差值会违反伪重复禁令，故最终锁定按训练种子配对；n=3 双侧最小 `p_raw=0.25`，Holm 后不会 `<0.05`，功效限制在 `power_note` 与论文 Threats to Validity 显式声明 |
| D17 | MAPPO 集中式 Critic 状态归一化 | 已落地：mappo_norm 开关 + 训练期更新/评估冻结 | 见 D21；Tier B 协议按 exp-006 的"与 v0.1.0 超参一致"要求沿用未归一化的 `mappo`，`mappo_norm` 目前只有 fake 引擎 A/B（marl-005），真实引擎对照列为遗留项 |
| D18 | 泛化实验的状态维度规则 | 已落地并由 exp-007 真实引擎验证（E7 完成）；MAPPO 处理方式对计划 padding 建议作有意调整 | `env.state()` 维度 `1 + 13N`（sim_time + N active + 12N 特征）由构造时 `n_aircraft` 决定。密度主表仅 IPPO/Rule/Random（45 行），MAPPO 单列（15 行）含 `state_dim_mismatch` 与 `handling`：**不做 padding/截断**，因评估只用 Actor 确定性 argmax 而 Actor 观测维度 `13+11K` 不随 N 变化，无需也不应经过 Critic。间隔维度 `{1,5,10}s`（36 行）每行附 `CROSS_INTERVAL_NOTE`（回报绝对值不可跨间隔比较）；另补几何扰动 `jitter_scale∈{2,3}` 与未见种子 `10..19`；邻机数 K 维度泛化显式裁剪 |
| D19 | 真实 BlueSky 引擎在同一场景指纹与同一种子下可复现 | 成立；当前核验未发现不可消除的随机性来源 | `scripts/check_determinism.py` 对 `crossing` / 2 架 / seed=0 / 20 步 / `RuleBasedPolicy` 核验：同环境两次 reset、关闭后重建 reset、两次独立运行的逐步快照与动作、回报，以及 `Replayer` 重放轨迹与仿真时间，差异均为 0.0；证据见 `results/determinism.json` |
| D20 | 训练出现数值异常时熔断并保留现场 | 采用默认阈值，不静默产出无效 run | `src/bluesky_pettingzoo/marl/guards.py` 对 loss/value/advantages/returns/entropy/logp 做有限性与量级检查；默认 `MAX_ABS_VALUE=1e6`、`MAX_GRAD_NORM_BEFORE_CLIP=1e4`（原 100，2026-12-21 修订，见下）、`OBS_BOUND=10`（仅统计，不熔断）；触发后 runner 将 run 标为 `failed` 并写 `guard.json`，保留已有 checkpoint 与 history |
| D21 | MAPPO 集中式 Critic 使用归一化全局状态 | 新增 `mappo_norm`，保留旧 `mappo` 路径 | `RunningMeanStd` 仅在训练期 `collect()` 更新，评估/推理冻结；mean/var/count 随 checkpoint 保存与加载；输出裁剪到 `[-10,10]`；`critic_state_norm=False` 与 v0.1.0 行为一致 |
| D22 | 评估路径与训练路径共用同一掩码语义和 checkpoint 参数 | 评估前从最终 checkpoint 重载；评估使用确定性 argmax | `PPOTrainer.evaluate(engine=...)` 使用协议引擎；训练 `select_actions(deterministic=False)` 与评估 `act()` 都经 Actor 的同一掩码处理；`checkpoint_every=0` 也强制保存最终 checkpoint |
| D23 | run 级分片与并发是长跑主要加速手段 | 按 run 序号取模分片；并发默认取协议 workers | `--shard i/n` 1-based 切片，并集等于全集、交集为空；`--workers N` 上限受 CPU 核数约束；并发必须保持 run 子进程隔离；多分片默认写独立汇总文件 |
| D24 | 单 run 内轨迹级并行只回传完整轨迹 | 主进程合并轨迹并统一 GAE；旧摘要采样器仅保留评估用途 | `TrajectorySampler` worker 使用随机采样，回传 PPO 所需全部数组与末尾 V(s_next)；chunk 末尾强制 truncation 以截断 GAE；协议用 `sampler_workers` 控制 |

- D19 覆盖范围：真实引擎状态推进、规则策略动作序列、同动作重放。它不证明 PPO/MAPPO 训练本身跨设备逐位一致；训练仍依赖固定 Python/numpy/torch/CUDA 随机源、协议哈希和 checkpoint 续训。
- D19 的重跑命令为 `mise run exp:determinism`；若更换 `bluesky-simulator` 版本、场景、步数或策略，必须重新核验并覆盖 `results/determinism.json`。
- 当前核验在 CPU 上完成；GPU 只影响神经网络更新与评估前向，不改变 BlueSky 引擎步进。带 CUDA 设备的正式实验需在 `run_meta.hardware` 中记录 GPU 与 torch 版本。
- D20 的阈值当前是代码常量，未进入协议 YAML；正式实验若需要调整，应作为独立任务加入协议校验并更新本决策。
- D20 修订（2026-12-21，真实引擎 Tier B 实测触发）：`MAX_GRAD_NORM_BEFORE_CLIP` 由 100 上调到 1e4。证据：`e4_real/merging/mappo/seed0` 第 7 个 rollout 出现单批次梯度尖峰 965.58、`e4_real/dense/mappo/seed2` 出现 136.06，两处熔断前的训练历史均健康（`grad_norm_before≈0.43`、`value_loss 0.01~0.04`、`entropy` 稳定、无 NaN/Inf），且 PPO 自身已按 `max_grad_norm=0.5` 裁剪梯度；原阈值把"单个 minibatch 尖峰"当成"训练发散"，属于误熔断。上调后阈值只捕捉真正的发散（1e6 量级仍熔断，由 `tests/unit/test_training_guards.py` 覆盖）。该阈值不参与训练数学，只决定"继续还是中断"，因此已完成的 34 个 run 不受影响；两个被熔断的 run 在新阈值下用 `--resume` 从 checkpoint 续跑完成。
- D20 的 `failed` run 可由 `--resume` 从最近 checkpoint 重试；重试耗尽后为 `abandoned`，两者都不进入汇总，避免无效结果污染统计。
- D21 的实现级 A/B 结果为：`mappo` 平均回报 -47.23、`mappo_norm` -28.72（fake 引擎、Crossing、2 训练种子、512 步）；仅证明归一化路径可用且方向正面，正式结论待真实引擎 Tier B 重跑。
- D22 的跨设备一致性在 CPU-only 环境中无法实测 CUDA；`scripts/check_eval_consistency.py` 会记录 `skipped_devices=[cuda]`，在带 CUDA 的机器上去掉跳过即可产出 `results/eval_consistency.json`。
- D23 的分片汇总文件默认带 `.shard{i}of{n}` 后缀，需由后续统计任务合并；每个 run 目录仍按 `RunSpec.key()` 唯一，重跑单个 shard 可复用 `--resume`。
- D24 的 fake 引擎 256 步基准显示 1/2/4/8 workers 吞吐为 279.74/20.73/19.23/17.75 steps/s，spawn 开销使短预算下加速比为负；exp-010 真实引擎复测 1/2/4/8 workers 为 253.56/3.38/1.94/0.95 steps/s（1 为同进程 fast path，2+ 为 spawn 独立引擎，加速比为负），结论一致：正式长跑用 run 级并行。
- D16 历史偏差（已闭环）：早期 `eval.json` 仅保存跨评估种子的 mean/std，后经 checkpoint 重评估回填了 `per_seed`（`eval.json` 含 `per_seed` / `per_seed_eval_seeds` 与 `results/e4_real_eval_perseed.json`）。`stats-001` 最终选择即使有了 `per_seed` 也**不**切换到 `eval_seed` 池化配对（那会把 3 个训练种子的 30 个 episode 当独立样本），而是固定 `pairing_unit=train_seed` 的 stage1 均值配对；`paired_method_differences` 保留仅供探索诊断并在 docstring 声明不用于显著性结论。
- D25（train-008）：长跑资源守护默认关闭，正式实验按需开启 `--max-steps/--max-wall-seconds/--memory-sample-every/--log-max-bytes/--log-backups`；熔断写 guard.json + resource.json，保留 checkpoint/history/run.log，可 --resume；worker 崩溃按 max_retries 上限重建进程池重试。Tier A 内存采样显示初始化峰值 ~514MB、稳态 ~230~250MB，无随步数单调增长。

### 4.1 后续落地修订（docs-005 回写，2026-12-23）

- **D11 对照实验定位**：FakeEngine 不用于正式结论主表，但 E8-c（A 组 Fake 训练）与 exp-012 fake 口径对照属于明确声明 `formal=false` 的科学对照组，协议哈希独立记录，不与 `e4_real.json` 混淆。
- **D14 断点补齐**：跨机器同步 `results/` 时 `.gitignore` 排除 `*.pt`，因此 `done` 记录与本地 checkpoint 存在性分离；`--resume` 现以“`done` 且 `checkpoint.pt` 存在”为跳过条件，保证新机器能补齐可评估 checkpoint。
- **D17 / D21 裁剪声明**：Tier B 主协议方法列表为 `random, rule, ippo, mappo`（与 v0.1.0 保持超参对齐），`mappo_norm` 未进入真实引擎 Tier B 正式基准；目前仅有 fake 引擎小预算 A/B（回报 -47.23 vs -28.72），不将其外推为真实引擎结论。
- **D18 K 维度与 `jitter_scale`**：E7 覆盖未见评估种子、密度、决策间隔与几何扰动四个维度；K 泛化裁剪原因是 Actor 观测维度随 K 改变（`own13 + 11K`），不属于冻结权重可直接评估的维度不变扰动。几何扰动用 `ScenarioRegistry`/`ParallelEnv` 可选参数 `jitter_scale` 实现，默认 `1.0` 时场景指纹与 v0.1.0/Tier B 完全一致（`exp:determinism` 指纹 `60dd248224347abe` 不变）。
- **D19 边界扩展说明**：D19 只保证同机同配置下引擎状态推进与重放确定性。E8-c 重建实验证实跨机器/跨线程（Windows vs Linux CPU、`OMP_NUM_THREADS` 差异改变 BLAS 归约顺序）下 PPO 混沌训练轨迹会显著发散（同协议同种子重训回报可相差数百）：科研复现承诺的是“协议 + 种子 + 超参 + 评估流程可重跑且本地自洽”，不承诺跨硬件 checkpoint 权重或回报逐位一致；论文 Threats to Validity 必须包含此条。


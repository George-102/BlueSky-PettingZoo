# 复现指南（Reproducibility）

## 1. 环境

- Python ≥ 3.11（v0.1.0 验证于 Windows + Python 3.12/3.13；阶段二 v0.2.0 正式验证于 **Linux CPU-only + Python 3.15.3**、bluesky-simulator==1.1.1、CPU-only torch）
- 依赖锁定：`uv.lock`（`bluesky-simulator==1.1.1`、`pettingzoo>=1.26,<1.27`、`gymnasium>=1.0`、`numpy>=1.26`、`pyyaml>=6.0`；torch 锁定 PyTorch CPU index，`uv.lock` 无 NVIDIA/CUDA 包）
- 命令入口：`mise run init` / `mise run verify`

## 2. 固定版本与锁定

```bash
git checkout <commit>
mise run install       # uv sync --extra dev --extra train --extra plot
uv run python -c "import bluesky, pettingzoo, gymnasium; print('ok')"
```

## 3. 场景复现

- 场景由 `ScenarioSpec`（含 `seed`）唯一决定；`ScenarioInstance.fingerprint` 覆盖规格与生成航班。
- 重放前校验指纹：

```python
from bluesky_pettingzoo.recording.replay import Replayer
record = Replayer(config=cfg, engine="fake").replay(scenario_instance, action_log)
```

若重建场景指纹不一致，`Replayer` 抛 `ValueError`。

## 4. 动作重放

- `BlueSkyParallelEnv` 内部保存每步 `action_log`（`sim_time`、提交时刻、执行时刻、原始动作、clipped 标记）。
- 重放时使用 `FakeEngine` 或 `bluesky` 引擎均可；确定性来自固定 `seed`、固定 `dt_sim` 与动作序列。
- 单元测试 `tests/unit/test_recording_eval.py::test_replayer_is_deterministic` 验证重放轨迹与原始 episode 一致。

### 4.1 真实引擎确定性核验

命令：

```bash
mise run exp:determinism
# 等价于：uv run python scripts/check_determinism.py --engine bluesky --steps 20
```

核验内容：

- 同 seed 在同一环境两次 `reset` 的初始快照；
- 关闭后重建环境，再以同 seed `reset` 的初始快照；
- 同 seed + `RuleBasedPolicy` 两次独立运行的逐步快照、动作序列与回报；
- `Replayer` 在真实引擎上重放同一动作序列后的轨迹与仿真时间。

结果写入 `results/determinism.json`。当前记录（`bluesky-simulator==1.1.1`，`crossing` / 2 架 / seed=0 / 20 步，场景指纹 `60dd248224347abe`）：

| 指标 | 值 |
| --- | --- |
| 同环境 reset 最大绝对差异 | 0.0 |
| 重建环境 reset 最大绝对差异 | 0.0 |
| 两次独立运行逐步快照最大绝对差异 | 0.0 |
| 动作序列一致 / 步数一致 | true / true |
| 回报最大绝对差异 | 0.0 |
| Replayer 轨迹最大绝对差异 | 0.0 |
| Replayer 仿真时间绝对差异 | 0.0 |
| `deterministic` | true |

结论：在当前核验范围内，真实引擎状态推进与动作重放可复现。该结论不覆盖 PPO/MAPPO 训练跨设备逐位一致；训练仍需固定随机源、按协议哈希续训，并在 `run_meta.hardware` 记录设备与 CUDA 信息。更换引擎版本、场景、seed、步数或策略后必须重跑本核验。

### 4.2 训练数值护栏与失败现场

- `PPOTrainer.update()` 对每个 minibatch 的 `policy_loss`、`value_loss`、`entropy`、`total_loss`、`value`、`advantages`、`returns`、`logp` 做有限性与量级检查；默认关键量绝对值上限 `1e6`。
- 梯度裁剪前的范数上限为 `1e4`（D20 修订：原 `100` 在真实引擎 Tier B 把正常单批次梯度尖峰误判为发散，上调后只拦截真正发散；详见 `docs/decisions.md` D20）；裁剪后范数必须不超过 trainer 的 `max_grad_norm`。裁剪前后范数写入每轮 `train_history.json`。
- `train_history.json` 还记录 `reward_scale`、`reward_scaled_abs_max`、`reward_nonfinite_count`、`obs_abs_max`、`obs_out_of_range_count`、`obs_bound`。观测越界只统计，不熔断。
- 触发熔断时，run 目录下 `progress.json` 状态为 `failed`，`error` 记录异常；`guard.json` 记录 `metric`、`value`、`detail`、`done_steps` 与最近 5 条训练历史。已有 `checkpoint.pt` 与 `config.json` 保留。
- `failed` run 可用 `--resume` 重试；超过 `--max-retries` 后为 `abandoned`。两者都不进入汇总结果。

### 4.3 评估路径一致性

- 评估使用协议声明的引擎（`engine=protocol.engine`），不再固定为 fake；训练与评估共用同一 `action_mask` 语义，Actor 先按掩码屏蔽 logits，训练随机采样、评估用确定性 argmax。
- 训练结束后从最终 `checkpoint.pt` 重载策略参数与状态归一化统计量再评估；`checkpoint_every=0` 也会强制保存最终 checkpoint。
- 同一 checkpoint 在固定评估种子集上两次评估的确定性指标必须一致；`env_steps_per_sec` 等墙钟指标不参与比较。
- 跨设备核验命令：

```bash
uv run python scripts/check_eval_consistency.py experiments/protocols/mappo_norm_ablation.yaml \
  --checkpoint results/mappo_norm_ablation/runs/mappo_norm_ablation/crossing/mappo_norm/seed0/checkpoint.pt \
  --method mappo_norm --seed 0 --devices cpu,cuda
```

- 结果写入 `results/eval_consistency.json`。CPU-only 环境自动跳过 cuda 并记录 `skipped_devices`；带 CUDA 的机器实际比较 CPU/CUDA 评估指标，`max_abs_diff` 需不超过 `tolerance`（默认 1e-4）。

## 5. 运行元数据

每次实验脚本在 `results/` 写入 `*_run_meta.json`：

- `config_snapshot`：完整配置快照
- `engine_version`：`bluesky-simulator==1.1.1`
- `platform_version`：平台版本 + Python 版本
- `git_commit`：当前提交

`results/` 与 `figures/` 可由脚本重新生成，论文图表全部来自 `results/*.json`，不手填数字。

## 6. 实验复现步骤（阶段二真实引擎正式口径）

完整操作细节（参数、分片、续训状态机、回传方式）见 **`docs/experiment_runbook.md`**。核心顺序：

```bash
mise run init                 # uv sync --extra dev --extra train --extra plot + verify
mise run exp:smoke            # FakeEngine 端到端协议冒烟（训练/续训/评估/校验）
mise run exp:determinism      # 真实引擎确定性核验（0.0 容差）

# Tier B 正式基准（36 runs：3 场景 × 4 方法 × 3 训练种子，评估种子 0..9）
mise run exp:real             # results/runs/e4_real/ + results/e4_real.json + _run_meta.json
mise run exp:validate         # check_results.py 协议/预算/种子/完整性门禁

# E7 泛化（先用 exp:e7:policies 准备 seed 0 策略到独立目录，再跑四维扫描）
mise run exp:e7:policies
mise run exp:e7

# E8-a/b 保真度与 E8-c sim-to-real 迁移
uv run python experiments/e8_fidelity.py
mise run exp:e8c:train        # FakeEngine 同预算训练 A 组（18 RL runs）
mise run exp:e8c              # 同一真实引擎评估集比较 A/B 组，写 CSV 与组级 CI

# 报表、显著性、图表同步与论文数字一致性
mise run exp:report           # 生成表/宏/必需图并同步 paper/cas-dc/figures
mise run stats:verify         # 从 results JSON 重算表逐格比对 + 宏与正文引用校验

# exp-012 两维度独立扫描（λ∈{0,0.5,1}、dt∈{1,5,10}s，正式预算，real 与 fake 双口径）
mise run exp:exp012
```

run 级分片与并发（每个 run 独立 spawn 子进程，1-based 分片）：

```bash
uv run python experiments/run_protocol.py experiments/protocols/e4_real.yaml   --shard 1/4 --workers 4 --device cpu --resume --out results/e4_real.shard1of4.json
```

`--workers 0` 使用协议默认 `workers`；并发数超过 CPU 核数会被拒绝。`--resume` 仅在 `status=done` **且** `checkpoint.pt` 存在时跳过；`done` 但缺 checkpoint 时 RL run 从 0 重训补齐、rule/random 基线重新评估并重建 checkpoint。

### 6.1 v0.1.0 历史 FakeEngine 口径复现（仅用于对照，非 v0.2.0 正式结论）

```bash
uv run python experiments/e1_api.py
uv run python experiments/e2_fidelity.py
uv run python experiments/e4_marl.py --full    # 5 训练种子 × 20 评估种子，写 e4_marl 相关文件，勿与 e4_real 混淆
uv run python experiments/e5_ablation.py
```

## 6.2 协议哈希、种子、命令与环境清单（脚本生成，与论文附录同步）

<!-- BPZ_REPRO_CHECKLIST_BEGIN -->
> 本块由 `scripts/build_repro_checklist.py` 自动生成；修改协议或命令后请运行 `mise run paper:repro` 同步，并用 `mise run paper:repro:check` 校验。论文附录通过 `\input{repro_appendix.tex}` 引用同一数据源。

### 协议 YAML 路径与完整语义 SHA-256

| 协议 YAML 路径 | 引擎 / formal | run 数 | 方法 | 完整协议 SHA-256 |
| --- | --- | --- | --- | --- |
| `experiments/protocols/smoke.yaml` | fake / false | 2 | rule, ippo | `302fdb18d4317ed0a524f5b7fece128e6fbe1b94e7f0dd085459e0dbaa0d20fe` |
| `experiments/protocols/tier_a.yaml` | bluesky / true | 4 | ippo, mappo | `52f5908687f6af231263874ca784df70bc28a0325ca81bd989f67577f3540a64` |
| `experiments/protocols/e4_real.yaml` | bluesky / true | 36 | random, rule, ippo, mappo | `335ab982a308da54c0767e7a2dd15c83b5d0ba0779e8fdc6b2ad9d11e69d5965` |
| `experiments/protocols/e8c_fake.yaml` | fake / false | 18 | ippo, mappo | `8cd5adbd1bd99a9d1d8702b2754cdb5a17bdd8933f92aae0d69f75e5134a0fb6` |
| `experiments/protocols/exp012_lambda_0p5.yaml` | bluesky / true | 18 | ippo, mappo | `ff9adcfa36cc4a18a615d34ab16a5e8c1987b95041a3aec482cb2245ccc20ef0` |
| `experiments/protocols/exp012_lambda_1p0.yaml` | bluesky / true | 18 | ippo, mappo | `628c284a6f8aae15f896511307cba6e06df113189d3eb03c6192b8347de6b14c` |
| `experiments/protocols/exp012_interval_1.yaml` | bluesky / true | 18 | ippo, mappo | `48955dce8f141fc52ad7ab6fdd64d867dac2b64e58ce9cf44094b8995d5779de` |
| `experiments/protocols/exp012_interval_10.yaml` | bluesky / true | 18 | ippo, mappo | `0108b52862ce01e9bc588f08b357ad20fd6c24a820c7c596706649bc25fb0f34` |
| `experiments/protocols/exp012_lambda_0p5_fake.yaml` | fake / false | 18 | ippo, mappo | `bb982a8dedd01e7c2927035ce3480d0cf4230fbbd93d29a1f2658696df37469c` |
| `experiments/protocols/exp012_lambda_1p0_fake.yaml` | fake / false | 18 | ippo, mappo | `c084a0d7651a537c632ee6d4b7a789c6005ed9fc88c242b39d3fb66d6a1eca39` |
| `experiments/protocols/exp012_interval_1_fake.yaml` | fake / false | 18 | ippo, mappo | `ddc588a2693149ba469381be103b81038d504cf6b9ae3f6ab624d92aff537d22` |
| `experiments/protocols/exp012_interval_10_fake.yaml` | fake / false | 18 | ippo, mappo | `54fc921f6556f73211e6dab503dfcef0981cfb27505836cc14e46fc2871d0ff0` |

### 核心协议训练与评估种子、预算表

| 协议 | 训练种子 | 评估种子 | 种子偏移 | 各场景训练预算 (env steps) | rollout 步数 |
| --- | --- | --- | --- | --- | --- |
| `smoke` | 0 | 10, 11 | 1000 | crossing: 64 | 32 |
| `tier_a` | 0, 1 | 0, 1, 2, 3, 4 | 1000 | crossing: 8192 | 1024 |
| `e4_real` | 0, 1, 2 | 0..9（连续 10 个） | 1000 | crossing: 16384, dense: 16384, merging: 32768 | 1024 |
| `e8c_fake` | 0, 1, 2 | 0..9（连续 10 个） | 1000 | crossing: 16384, dense: 16384, merging: 32768 | 1024 |

补充种子口径：E7 泛化仅用训练种子 0（单训练种子描述性），评估种子 0..9，未见评估种子 10..19；E8-c 两组均为训练种子 0、1、2 与评估种子 0..9；E5 快速探索消融为评估种子 0、1、2。

### 可执行运行命令清单

| 阶段 | 命令 | 说明 |
| --- | --- | --- |
| 环境安装与全量测试门禁 | `mise run init` | 执行 uv sync --extra dev --extra train --extra plot，随后自动跑 ruff、mypy 与单元/API 测试。 |
| 不重复同步依赖的快速验证 | `mise run verify` | 已装好依赖时运行 lint、mypy、tests/unit 与 tests/api。 |
| 协议端到端冒烟（FakeEngine） | `mise run exp:smoke` | 覆盖协议校验、训练、模拟中断、续训、评估与 run_meta 共 6 步；产物写 results/smoke/（已被 gitignore 忽略）。 |
| 真实引擎确定性核验 | `mise run exp:determinism` | 真实 BlueSky 状态推进与动作重放，容差 0.0；场景指纹须与 60dd248224347abe 一致。 |
| Tier A 真实引擎链路验证（标准命令） | `uv run python experiments/run_protocol.py experiments/protocols/tier_a.yaml --device cpu --workers 2 --resume` | 完整 4 runs、8192 环境步/训练 run、2 训练种子、5 评估种子；默认写 results/tier_a.json 与 results/runs/tier_a/。 |
| Tier A 隔离目录复跑（不覆盖已归档结果） | `uv run python experiments/run_protocol.py experiments/protocols/tier_a.yaml --device cpu --workers 2 --out /tmp/bpz_tier_a_verify/tier_a.json --run-root /tmp/bpz_tier_a_verify --max-steps 9000 --max-wall-seconds 14400` | 在独立目录实跑完整 Tier A 预算；max-steps=9000 高于 8192 训练步，仅作防挂死守护熔断，不改变协议预算或哈希。 |
| Tier B 正式基准与结果门禁 | `mise run exp:real && mise run exp:validate` | 36 runs（3 场景与 4 方法组合，3 训练种子）；--resume 在缺 checkpoint 时会重训补齐对应 run。 |
| Tier B run 级分片示例（4 分片之第 1 片） | `uv run python experiments/run_protocol.py experiments/protocols/e4_real.yaml --shard 1/4 --workers 4 --device cpu --resume` | run 级 1-based 分片，自动写独立 shard 汇总文件；多分片可在不同机器并行后回传合并。 |
| E7 泛化（seed 0 策略准备与四维扫描） | `mise run exp:e7:policies && mise run exp:e7` | 策略写入 results/e7_policies（单训练种子描述性口径），随后扫描密度、决策间隔、未见种子与几何扰动。 |
| E8-a/b 保真度与 E8-c sim-to-real 迁移 | `uv run python experiments/e8_fidelity.py && mise run exp:e8c:train && mise run exp:e8c` | 先算两引擎运动学/奖励一致性，再训练 A 组 Fake 策略并在真实引擎上配对评估 A/B 组。 |
| 正式双维消融（奖励共享与决策间隔独立扫描） | `mise run exp:exp012` | e12_ablation.py --train-real --train-fake --report，Tier B 预算与 3 训练种子；已训完时仅重出报告用 mise run exp:exp012:report。 |
| 统计表、宏、图表与论文数字一致性 | `mise run exp:report && mise run stats:verify` | 生成 results/tables/ 下统计表、paper_extra_tables.json、合并 numbers.tex 及 11 张图并逐格重算核验。 |
| 首次准备用户态 LaTeX 环境 | `mise run paper:deps` | 无需 root，安装固定版本 TinyTeX 与 els-cas-templates、unicode-math 等宏包，并生成静态 Noto CJK bpz-fonts.tex。 |
| 生成并核验附录复现清单 | `mise run paper:repro && mise run paper:repro:check` | 同步刷新 results/tables/repro_manifest.json、paper/cas-dc/repro_appendix.tex 与本文件标记块。 |
| 构建论文 PDF | `mise run paper:build` | 自动重算报表与图、校验数字宏和复现清单同步、XeLaTeX 编译两遍且 missing_chars=0 并检查 PDF 负号字形。 |

### 硬件与依赖版本

| 项目 | 版本 / 配置 |
| --- | --- |
| 操作系统 | Linux (7.3.10-300.fc45.x86_64) |
| CPU 型号 | Intel(R) Core(TM) Ultra 5 125H |
| 物理核 / 逻辑线程 | 14 / 18 |
| 内存容量 (GiB) | 30.8 |
| 计算设备 / CUDA 可用 | cpu / false |
| Python（运行环境 / 要求） | 3.15.3 / >=3.11 |
| bluesky-simulator | 1.1.1 |
| torch | 2.16.0+cpu |
| pettingzoo | 1.26.1 |
| gymnasium | 1.4.0 |
| numpy | 2.5.5 |
| TinyTeX 固定版本 | v2026.12.04 |
| TeX 数学与中文字体 | unicode-math + STIXMath-Regular.otf；fontset=none + 静态 Noto Serif/Sans CJK TTC |

### 复现容差与限制声明

- 引擎状态推进与动作重放确定性：同一 BlueSky 版本、同一配置与种子下最大绝对误差为 0.0（证据：results/determinism.json 与 results/tier_b_replay.json）。
- 同一机器、相同线程环境下同一 checkpoint 两次评估：确定性指标容差取 rtol=1e-6, atol=1e-9；墙钟 wall_time、吞吐 env_steps_per_sec、内存峰值与硬件元数据不参与逐位一致性比较。
- 跨机器或跨 OMP/BLAS 线程数的 PPO/MAPPO 从零训练不保证权重与回报逐位一致：应核对协议 SHA-256、训练与评估种子、预算步数与超参一致，并对照两级聚合的统计分布与效应方向。
- Tier A 默认路径的断点续训说明：--resume 仅在 progress.json 为 done 且 checkpoint.pt 存在时跳过；若克隆仓库中 Tier A 仅有结果 JSON 而缺 .pt，直接对默认目录加 --resume 会重训并覆盖本地结果，因此在已有归档仓库上做验证请使用上方隔离目录命令。
- 统计功效声明：正式 Tier B 为 3 个独立训练种子，配对单位 train_seed（n_pairs=3），Wilcoxon 双侧最小未校正 p 值为 0.25，Holm 校正后不显著结果须全部如实报告并结合 CI 与效应量解读；E7 为单训练种子描述性结果。
<!-- BPZ_REPRO_CHECKLIST_END -->

## 7. 已知复现限制

- BlueSky 为进程级全局单例：同进程只允许一个 `BlueSkyAdapter`，并行需使用多进程（每进程一个实例）。
- 性能数据依赖硬件；论文中报告时需同时给出运行环境。`results/e3_perf_real.json` 为 exp-010 吞吐复测口径（$N$ 为 1/5/10/20/50、每档 20 环境步，`e3_perf_real_run_meta.json` 记录 `python==3.12.16`），区别于早期初测 `e3_perf.json`（含 $N=100$、每档 15 步）；论文同时披露两者及来源。
- **跨机器/跨线程 RL 训练非逐位一致**：D19 确定性仅覆盖引擎状态推进与固定动作序列重放（容差 0.0）。PPO/MAPPO 训练对 BLAS/OMP 线程归约顺序极其敏感（E8-c 实测 Linux 与 Windows 同协议同种子重训后回报可相差数百）：在新机器 `--resume` 补齐缺失 checkpoint 后，确定性指标**不**与归档 `eval.json` 逐位比对，而应核对协议 sha256、训练/评估种子、预算步数与超参一致，并做统计级对照。仅在同一机器、相同线程环境重复同一 checkpoint 评估时，确定性指标容差取 `rtol=1e-6, atol=1e-9`（与 `stats.verify_consistency` 一致）；墙钟（`wall_time`）、吞吐（`env_steps_per_sec`）、内存峰值与硬件元数据不参与逐位一致性判定。
- **统计功效限制**：Tier B 正式口径为 3 训练种子 × 10 评估种子（非 v0.1.0 的 5×20）；统计推断按训练种子 stage1 均值配对（`n_pairs=3`），Wilcoxon 双侧最小 `p_raw=0.25`，Holm 后无显著项，须同时报告效应量与 CI。
- **A 组 checkpoint 来源**：v0.1.0 与部分早期环境的 `checkpoint.pt` 未随 Git 归档（`.gitignore` 排除 `*.pt`），跨机器回传后本地重建的 checkpoint 只保证本地自洽 A/B，与原机策略非逐位等价。

## 8. 论文构建与数字一致性

```bash
mise run paper:deps     # 无 root 安装用户态 TinyTeX + cas-dc.cls 并生成静态 Noto CJK 字体配置（bpz-fonts.tex）
mise run paper:build    # 自动重算报表/图表并同步、校验论文数字宏、XeLaTeX 编译两遍且强制 missing_chars=0
mise run stats:verify   # 单独运行完整链路：results JSON 重算统计表 -> 宏定义 -> main.tex 宏引用逐格比对
```

- 依赖：TinyTeX 用户目录 `~/.TinyTeX`（或由 PATH 提供的 TeX Live）含 `cas-dc.cls`、`ctex`、`xeCJK` 等；中文采用 `fontset=none` + 系统静态非可变 Noto CJK `.ttc` 显式 `Path`（非 Windows `fontset=windows`，也不是不存在的 Fandol 字体），避免可变字体 `VF.ttc` 导致 `xdvipdfmx` 损坏 PDF。
- 数字来源：正文与各结果表通过 `\input{numbers.tex}` 引用由 `results/tables/stats_table.json` 与 `paper_extra_tables.json` 生成的 `\Bpz...` 宏；`% BPZ_TABLE_BEGIN/END` 块内禁止手写小数。
- 复现清单同步：附录末尾 `\input{repro_appendix.tex}` 与本文 §6.2 标记块均由 `scripts/build_repro_checklist.py` 生成；`mise run paper:repro` 刷新，`mise run paper:repro:check` 校验，`paper:build` 自动强制执行同步检查。
- 数学字体：为避免 `cas-dc` legacy stix 在 XeLaTeX+ctex TU 编码下把数学负号映射成 `*` 形错字，导言区显式加载 `unicode-math` 并设置 `STIXMath-Regular.otf`；`build_paper.py` 在 `pdftotext` 可用时额外检查负号未渲染为 `*`。
- 产物：`paper/cas-dc/main.pdf`；`build_paper.py` 在 `missing_chars != 0`、图表缺失/未刷新、结果门禁失败或数字宏不一致时一律非零退出。

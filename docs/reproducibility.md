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

## 7. 已知复现限制

- BlueSky 为进程级全局单例：同进程只允许一个 `BlueSkyAdapter`，并行需使用多进程（每进程一个实例）。
- 性能数据依赖硬件；论文中报告时需同时给出运行环境。
- **跨机器/跨线程 RL 训练非逐位一致**：D19 确定性仅覆盖引擎状态推进与固定动作序列重放（容差 0.0）。PPO/MAPPO 训练对 BLAS/OMP 线程归约顺序极其敏感（E8-c 实测 Linux 与 Windows 同协议同种子重训后回报可相差数百）：在新机器 `--resume` 补齐缺失 checkpoint 后，确定性指标**不**与归档 `eval.json` 逐位比对，而应核对协议 sha256、训练/评估种子、预算步数与超参一致，并做统计级对照。仅在同一机器、相同线程环境重复同一 checkpoint 评估时，确定性指标容差取 `rtol=1e-6, atol=1e-9`（与 `stats.verify_consistency` 一致）；墙钟（`wall_time`）、吞吐（`env_steps_per_sec`）、内存峰值与硬件元数据不参与逐位一致性判定。
- **统计功效限制**：Tier B 正式口径为 3 训练种子 × 10 评估种子（非 v0.1.0 的 5×20）；统计推断按训练种子 stage1 均值配对（`n_pairs=3`），Wilcoxon 双侧最小 `p_raw=0.25`，Holm 后无显著项，须同时报告效应量与 CI。
- **A 组 checkpoint 来源**：v0.1.0 与部分早期环境的 `checkpoint.pt` 未随 Git 归档（`.gitignore` 排除 `*.pt`），跨机器回传后本地重建的 checkpoint 只保证本地自洽 A/B，与原机策略非逐位等价。
- BlueSky 为进程级全局单例：同进程只允许一个 `BlueSkyAdapter`，并行需使用多进程（每进程一个实例）。
- 性能数据依赖硬件；论文中报告时需同时给出运行环境（当前 `results/e3_perf_real.json` 为 Linux CPU 复测，区别于 v0.1.0 Windows 的 `e3_perf.json`）。

## 8. 论文构建与数字一致性

```bash
mise run paper:deps     # 无 root 安装用户态 TinyTeX + cas-dc.cls 并生成静态 Noto CJK 字体配置（bpz-fonts.tex）
mise run paper:build    # 自动重算报表/图表并同步、校验论文数字宏、XeLaTeX 编译两遍且强制 missing_chars=0
mise run stats:verify   # 单独运行完整链路：results JSON 重算统计表 -> 宏定义 -> main.tex 宏引用逐格比对
```

- 依赖：TinyTeX 用户目录 `~/.TinyTeX`（或由 PATH 提供的 TeX Live）含 `cas-dc.cls`、`ctex`、`xeCJK` 等；中文采用 `fontset=none` + 系统静态非可变 Noto CJK `.ttc` 显式 `Path`（非 Windows `fontset=windows`，也不是不存在的 Fandol 字体），避免可变字体 `VF.ttc` 导致 `xdvipdfmx` 损坏 PDF。
- 数字来源：正文与 E4 主表通过 `\input{numbers.tex}` 引用由 `results/tables/stats_table.json` 生成的 `\Bpz...` 宏；`% BPZ_TABLE_BEGIN/END` 块内禁止手写小数。
- 产物：`paper/cas-dc/main.pdf`；`build_paper.py` 在 `missing_chars != 0`、图表缺失/未刷新、结果门禁失败或数字宏不一致时一律非零退出。

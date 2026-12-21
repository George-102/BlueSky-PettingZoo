# 复现指南（Reproducibility）

## 1. 环境

- Python ≥ 3.11（当前验证环境：Python 3.13.14，Windows）
- 依赖锁定：`uv.lock`（`bluesky-simulator==1.1.1`、`pettingzoo>=1.26,<1.27`、`gymnasium>=1.0`、`numpy>=1.26`、`pyyaml>=6.0`）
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
- 梯度裁剪前的范数上限为 `100`；裁剪后范数必须不超过 trainer 的 `max_grad_norm`。裁剪前后范数写入每轮 `train_history.json`。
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

## 6. 实验复现步骤

```bash
mise run init
uv run python experiments/e1_api.py
uv run python experiments/e2_fidelity.py
uv run python experiments/e3_perf.py --engine bluesky --steps 15 --n-list 1,5,10,20,50
uv run python experiments/e4_marl.py          # 完整：--full
uv run python experiments/e5_ablation.py
uv run python experiments/e6_figures.py
```

run 级分片与并发（每个 run 仍独立子进程）：

```bash
# 4 个分片，每片最多 4 个并发 run；分片汇总写入带 .shard i of n 后缀的 JSON
uv run python experiments/run_protocol.py experiments/protocols/e4_real.yaml \
  --shard 1/4 --workers 4 --device cuda

# 重跑失败或中断的分片，跳过 done run 并从 checkpoint 续训
uv run python experiments/run_protocol.py experiments/protocols/e4_real.yaml \
  --shard 1/4 --workers 4 --device cuda --resume
```

`--workers 0` 表示使用协议中的 `workers`；并发数超过 CPU 核数会直接拒绝。分片产物默认写入 `results/<protocol>.shard<i>of<n>.json`，待统计任务合并。

单 run 内轨迹级采样由协议字段 `sampler_workers` 控制（默认 1）：worker 回传完整 PPO 轨迹，主进程合并并统一 GAE。实现级吞吐基准：

```bash
uv run python scripts/bench_rollout_sampler.py --steps 256 --workers 1,2,4,8
```

结果写入 `results/rollout_sampler_bench.json`；短预算 fake 引擎主要测量 spawn 开销，正式加速比需用真实引擎长预算复测。

## 7. 已知复现限制

- BlueSky 为进程级全局单例：同进程只允许一个 `BlueSkyAdapter`，并行需使用多进程（每进程一个实例）。
- 性能数据依赖硬件；论文中报告时需同时给出运行环境。
- 快速模式 E4/E5 仅用于冒烟与开发验证，论文正式结果需使用 `--full`（3 场景 × 5 训练种子 × 固定 20 评估种子）重新运行。
- E4 `--full`：IPPO/MAPPO 超参 `hidden=[64,64], epochs=10, minibatch=64, lr=2e-3, reward_scale=0.02`，每次 rollout 1024 步；训练预算 Crossing/Dense 16384 步、Merging 32768 步；训练场景种子 `1000 + 训练种子 + rollout 序号`（与评估种子 0..19 不重叠）。单机 CPU 全量约 1 小时；可用 `--scenarios/--methods/--merge-results` 增量重跑（例如 `--full --scenarios merging --methods ippo --out results/x.json` 后合并）。

## 论文构建

```bash
mise run paper:build    # 同步 figures/ 并用 XeLaTeX 编译 paper/cas-dc/main.tex（两遍）
```

- 依赖：TeX 发行版需包含 `els-cas-templates`（`cas-dc.cls`）、`ctex` 与 `xeCJK`；Windows 下 `fontset=windows` 使用系统宋体/黑体。
- 产物：`paper/cas-dc/main.pdf`（7 页）；构建脚本会检查并报告 `Missing character` 数量（应为 0）。
- 修改 `results/*.json` 后先运行 `uv run python experiments/e6_figures.py`，再执行 `mise run paper:build`，确保图表与论文数字一致。

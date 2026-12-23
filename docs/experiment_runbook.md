# 实验运行手册（Runbook）

本手册面向在新机器（尤其 CPU-only Linux）上执行真实 BlueSky 实验、断点续训、评估、统计报表与结果回传的操作者。所有正式命令优先通过 `mise` 任务或 `uv run` 执行，不依赖手改代码内默认参数。

## 0. 环境准备与标准入口

```bash
mise run init            # uv sync --extra dev --extra train --extra plot + ruff + mypy + unit/api 测试
mise run verify          # 标准验证路径（同一 verify 子任务）
mise run test:unit       # 仅单元测试（FakeEngine，无需真实导航数据）
mise run test:api        # PettingZoo Parallel API 合规测试
mise run test:integration # 真实 BlueSky 集成测试
mise run exp:smoke       # 端到端协议冒烟：训练→checkpoint→中断续训→评估→run_meta（FakeEngine，产物在 results/smoke/）
mise run exp:determinism # 真实 BlueSky 确定性核验（reset/重建/两次运行/Replayer 重放，写 results/determinism.json）
```

说明：
- 本仓库默认锁定 CPU-only PyTorch（`pyproject.toml` 的 `[tool.uv.sources]` 指向 `pytorch-cpu`，`uv.lock` 不含 NVIDIA/CUDA 包）。若在有 CUDA 的机器上需要 GPU 更新，需自行切换 torch index 并在协议中设 `--device cuda`，同时接受跨硬件非逐位一致（见 `docs/reproducibility.md` §7）。
- `compare` extra（`bluesky-gym`、`stable-baselines3`）**不属于**阶段二正式方法集（Random / Rule / IPPO / MAPPO），不进入默认 `mise run install` 与 `verify`；仅在后续外部基线对比研究时显式 `uv sync --extra compare`。
- BlueSky 首次运行会生成导航缓存（如 `$HOME/bluesky/cache/navdata.p`），首次启动日志中的 `Loading global navigation database...` 属正常现象。

## 1. 训练命令（正式与对照）

正式协议位于 `experiments/protocols/`，YAML 声明 `engine`、`formal`、场景与覆盖参数 `overrides`、方法、训练/评估种子、按场景预算、`rollout_steps`、超参、`device`、`workers`、`out_root` 与可选 `sampler_workers`。协议内容 sha256（与 YAML 排版无关）写入每 run 的 `progress.json` 与 `run_meta`。

| 实验 | mise 任务 / 命令 | 引擎 / `formal` | 输出目录与汇总 | 预算 / 种子 |
| --- | --- | --- | --- | --- |
| Tier A 链路验证 | `uv run python experiments/run_protocol.py experiments/protocols/tier_a.yaml --workers 2 --resume --max-retries 2 --out results/tier_a.json` | bluesky / 见 YAML | `results/runs/tier_a/`、`results/tier_a.json` | crossing 4 架，8192 步，2 训练种子 |
| Tier B 正式基准（E4） | `mise run exp:real`（workers 4，可改 `--workers`） | bluesky / true | `results/runs/e4_real/`、`results/e4_real.json` + `_run_meta.json` | 3 场景 × {random, rule, ippo, mappo} × 3 训练种子 = 36 runs；crossing/dense 16384、merging 32768 步 |
| E7 泛化策略准备 | `mise run exp:e7:policies` | bluesky | `results/e7_policies/`（gitignore） | seed 0 的 IPPO/MAPPO 独立策略，不覆盖 Tier B |
| E8-c Fake 训练（A 组） | `mise run exp:e8c:train` | fake / false | `results/runs/e8c_fake/`、`results/e8c_fake.json` | 与 Tier B 同预算/超参/3 训练种子，共 18 RL runs（rule/random 无 checkpoint 不参与迁移配对） |
| exp-012 消融（real + fake） | `mise run exp:exp012` | real: bluesky / true；对照: fake / false | `results/exp012_real/`、`results/exp012_fake/`、`results/e12_ablation.json` | λ∈{0,0.5,1} 与 dt∈{1,5,10}s 两维独立扫描，非参考点各 18 RL runs（2 方法 × 3 种子 × 3 场景），正式预算，3 训练种子 |

通用 `run_protocol.py` 调用形式（用于自定义子集或守护参数）：

```bash
uv run python experiments/run_protocol.py experiments/protocols/e4_real.yaml \
  --device cpu --workers 4 --resume --max-retries 2 \
  --out results/e4_real.json
# 可选过滤与守护参数（默认全部关闭）：
#   --methods ippo,mappo --train-seeds 0,1 --scenarios crossing,merging
#   --max-steps N --max-wall-seconds S --memory-sample-every K --log-max-bytes B --log-backups M
```

## 2. 分片与断点续训

### 2.1 Run 级分片（多机 / 多批次）

```bash
# 分成 4 片，第 1 片（1-based：1/4 .. 4/4），每片最多 4 个并发 run 子进程
uv run python experiments/run_protocol.py experiments/protocols/e4_real.yaml \
  --shard 1/4 --workers 4 --device cpu --resume \
  --out results/e4_real.shard1of4.json
```

- `--shard i/n` 按展开 run 序号取模切片，并集等于全集、交集为空；不指定 `--out` 时分片默认写 `results/<protocol>.shard<i>of<n>.json`（若指定统一 `--out` 则写指定文件，建议按片指定文件名避免覆盖）。
- 多分片汇总合并前使用 `experiments/check_results.py` 校验完整协议 36 个非基线 run（rule/random 也会展开，Tier B 总展开 run 数按协议 `expand_runs()` 为准，基线 run 同样落 `runs/` 目录）是否齐全、`done`、预算足步、协议哈希一致。报表入口 `report.py --protocol ... --meta ... --run-root ...` 会自动执行该校验，失败在写表/画图前抛错退出。

### 2.2 `--resume` 状态规则（重要）

| run 目录状态 | `--resume` 行为 |
| --- | --- |
| `done` 且 `checkpoint.pt` 存在 | 直接跳过训练与评估，读取已有结果返回（幂等） |
| `done` 但 `checkpoint.pt` 缺失（如跨机器只传 JSON 未传 `*.pt`） | **不跳过**：打印提示并从 0 重训以重建可评估 checkpoint（同机同线程下确定性指标一致；跨机/跨线程可能非逐位一致） |
| `running` / `checkpointed`（中断） | 从最近 checkpoint 恢复模型/优化器/RNG 与已完成步数，继续训练剩余 rollout |
| `failed` | 按 `--max-retries`（默认上限内）重试；重试超限进入 `abandoned` 并保留现场（`guard.json` / `error`） |
| `abandoned` | 不进入汇总与统计，需明确处理后再重跑 |

run 内部用 spawn 子进程隔离（避免 BlueSky 模块级全局单例冲突）；训练场景种子为 `train_seed_offset + train_seed + rollout_idx`，与评估种子集合强制不相交（协议校验拒绝重叠）。

## 3. 评估命令

- 训练内建评估：每个 run 训练结束后由 `runner` 自动加载最终 `checkpoint.pt`（含 `RunningMeanStd` 归一化统计量，评估冻结）在协议 `eval_seeds` 上做确定性 argmax 评估，写入 `eval.json`（`metrics`、`per_seed`）并更新 `progress.json`。
- E8-c 迁移评估：`mise run exp:e8c`（workers 8）→ `results/e8c_sim2real.json` + `results/tables/e8c_sim2real.csv`；仅重算组级统计而不重跑仿真用 `mise run exp:e8c:reaggregate`。
- E7 泛化扫描：`mise run exp:e7`（要求已跑 `exp:e7:policies` 或在命令参数中指定 `--run-root`）→ `results/e7_generalization.json`、`results/tables/e7_degradation.csv`（及 `.json`）、`figures/fig_generalization_heatmap.png`。
- 逐评估种子回填（对老结果）：`mise run exp:backfill`（用 checkpoint 重评估回填 `eval.json` 的 `per_seed`，均值不一致则拒绝写入）。
- 重放核验：`mise run exp:replay`（抽查 checkpoint 动作序列 Replayer 一致性）与 `mise run exp:determinism`。
- 聚合报表与统计表：`mise run exp:report`（前置协议校验 → `stats_table.json`/`significance_table.json` + `main_table.csv`/`significance_table.csv` → 11 张必需图严格重生成并同步 `paper/cas-dc/figures` → `verify_consistency(strict=True)` → `figures_manifest.json` 与 `e4_real_macros.tex` / `paper/cas-dc/numbers.tex`）。

## 4. 产物清单（每 run 与全局）

每个 run 目录 `results/runs/<exp>/<scenario>/<method>/seed<k>/`（或自定义 `run_root` 下）包含：

| 文件 | 内容 | 是否入 Git |
| --- | --- | --- |
| `config.json` | 协议 run 片段 + 合并 `scenario.overrides` 后的环境配置 | 是 |
| `progress.json` | `status`、`done_rollouts`、`done_steps`、`history`、`protocol_sha256`、`run_key`、`error` | 是 |
| `checkpoint.pt` | 模型 + 优化器 + 归一化统计 + RNG 状态 | **否**（`*.pt` 在 `.gitignore`） |
| `train_history.json` | 各 rollout 训练指标（loss、熵、梯度范数、奖励尺度与越界统计等） | 是 |
| `eval.json` | `metrics`、`eval_seeds`、`per_seed`（逐评估种子指标） | 是 |
| `run.log` | 该 run 训练/续训日志（超限可轮转） | 视目录（e4_real 已入库） |
| `resource.json` / `guard.json` | 开启资源守护或触发数值/资源熔断时写入 | 条件产生 |

全局产物：`results/<exp>.json`（runs 聚合数组）、`results/<exp>_run_meta.json`（协议 sha256、config 快照、torch/BlueSky 版本、git commit、`hardware`：device/cpu/torch/cuda/gpu）、`results/tables/*`、`figures/*.png`、`paper/cas-dc/main.pdf`。

## 5. 结果回传方式

1. **Git 方式（本仓库采用）**：提交正式结果 JSON、`run_meta`、各 run 的 JSON 状态与 `results/tables/`、确定性 `figures/` 与论文宏/PDF 到分支；`*.pt` 不入库以控制仓库体积。
2. **含 checkpoint 的完整回传（推荐用于跨机器严格 A/B）**：若要避免目标机器重训导致策略轨迹差异，用 `rsync -av --include='*/' --include='*.pt' --include='*.json' --exclude='*' results/runs/ user@host:/path/results/runs/` 单独同步 `checkpoint.pt`；只要 `checkpoint.pt` 齐全，目标机 `--resume` 会直接跳过训练。
3. **只传 JSON 的回传**：传汇总 JSON + run 目录 JSON 后，`--resume` 在目标机自动补齐缺失 checkpoint（见 §2.2）。必须注意：补训的 checkpoint 与原机策略在跨硬件/线程环境下**不逐位一致**（如 E8-c 的 A 组重建口径），论文与实验日志必须声明这一点。

## 6. 一键复现与校验入口

- `mise run stats:verify`：从 `results/e4_real.json` 重算统计表逐格比对，核验 421 个宏定义、numbers.tex 同步与 `main.tex` 引用一致性（正文表格块禁手写小数）。
- `mise run paper:deps`：无 root 安装/校验用户态 TinyTeX + `cas-dc.cls` + 静态 Noto CJK 配置（`bpz-fonts.tex`）。
- `mise run paper:build`：自动 `ensure_fonts_tex` → 报表与严格图表同步 → 数字宏门禁 → XeLaTeX 两遍编译，强制 `missing_chars=0`。
- `mise run reproduce`：干净 CPU-only 环境的一键复现入口（对应 `repro-001`，详见任务收尾后的文档更新）。

# 会话交接（paper-003 刷新，2026-12-23 23:35）

> **最新状态（2026-12-23 23:55，`repro-001` 实现提交 `cf33613` 后）**：`feature_list.json` 共 88 项，`passing` 84 项，`in_progress` 1 项（`repro-001`）。已完成含 `docs-003`（`378e852`）、`paper-002`（`91e5521`，论文真实引擎重写 + 959 宏 + 数学负号字体根因修复，13 页 PDF missing_chars=0）与 `paper-003`（`381544a`，复现清单脚本 + 论文附录 C，16 页 PDF missing_chars=0，12 个完整 64 位哈希 PDF 文本可提取，`mise run verify` 全绿）。
> 剩余：`exp-012`（后台 `--workers 10` 运行中，日志 `/tmp/exp012_run.log`，4 个 real 点已完成，正在跑 fake 对照；为守 `single_active_feature` 暂保持 `not_started`，跑完验收后一次性置 `passing`）、`repro-001`（`mise run reproduce` 已在当前工作区与 `/tmp/bpz_clean_clone` 干净 clone 实测通过，16 项确定性指标逐项 0.0 差异，证据见 `docs/experiment_log.md` §18；待 `exp-012` 收尾后在最终提交复核并置 `passing`）、`release-003`（发布前检查清单与自评）、`release-002`（v0.2.0 GitHub 可自动发布；**无 `ZENODO_TOKEN` 前不得标 passing**）。
> 已验证复现链路：`mise run exp:smoke` 6/6 步 SMOKE_OK；按附录 C.3 命令在 `/tmp/bpz_tier_a_verify` 完整隔离复跑 Tier A 通过（`TIER_A_EXIT=0`，4 runs × 8192 步，协议哈希 `52f59086…` 一致，证据见 `docs/experiment_log.md` §17）。
> 运行环境：沙箱内 `mise`/`uv`/`git` 需经 `/tmp/bpz-host.sh '<cmd>'` 在宿主根文件系统执行。严禁同时跑其他重型训练干扰 `exp-012`（E3 吞吐测量尤其需要空载）。


## 当前已验证（真实引擎口径）

- 平台三层架构、PettingZoo Parallel API、确定性重放、IPPO/MAPPO 训练器、协议化实验编排与资源守护均在 Linux CPU（Python 3.15.3、CPU-only torch）上验证通过；最近一次完整 `mise run verify`（ruff + mypy 71 文件 + unit/api 测试）全绿。
- 已完成并推送的里程碑（分支 `phase2-real-engine`，远端 `origin/phase2-real-engine` 同步）：
  - `exp-006` Tier B 真实基准 36/36 完成（`results/e4_real.json`，协议 sha256 `335ab982a308…`）及 `exp:validate` 门禁；
  - `stats-001` 训练种子 stage1 两级聚合 + 配对 bootstrap CI + Wilcoxon/Holm + 效应量；`stats-002` 报表/论文前置协议校验；`stats-003` 11 张必需图严格重生成 + 确定性 PNG + 同步 `paper/cas-dc/figures`；`stats-004` `numbers.tex`（421 个宏）与 `mise run stats:verify` 全链路比对；
  - `exp-007` E7 泛化（`results/e7_generalization.json`、退化 CSV、热力图）、`exp-011` E8-c 迁移（`results/e8c_sim2real.json`、组级 CI、迁移结论入 `docs/experiment_log.md` §16）；
  - `infra-004` `mise run paper:deps` 与 `mise run paper:build`（用户态 TinyTeX + cas-dc，静态 Noto 字体，`missing_chars=0`，7 页 PDF）；
  - `docs-005` 详细设计 §9.1 / `architecture.md` / `decisions.md` 回写。
- 发布状态：`release-001` 在 `feature_list.json` 为 **`passing`**，且与本文件一致：tag `v0.1.0` 指向 `391cfce1c4855d32e723b8421e75d880217bbfe5`，GitHub Release（含 `bluesky-pettingzoo-0.1.0.tar.gz`）与 Zenodo DOI `10.5281/zenodo.25473685` 均已存在（`results/zenodo_release.json`、`docs/zenodo_doi.txt`）。

## 当前后台正在运行的任务（重要）

- **exp-012 正式消融训练正在后台运行**：进程命令 `uv run python experiments/e12_ablation.py --train-real --train-fake --report --workers 10`（外层脚本包装 PID 与运行状态可用 `pgrep -af e12_ablation.py` 查询），日志文件 **`/tmp/exp012_run.log`**（成功结束时末尾写 `EXIT=0`）。
- 执行顺序：4 个 real 协议（`exp012_lambda_0p5`、`exp012_lambda_1p0`、`exp012_interval_1`、`exp012_interval_10`，各 18 RL runs，输出到 `results/exp012_real/`）→ 对应 4 个 `_fake` 协议（输出 `results/exp012_fake/`）→ 自动调用 `report` 生成 `results/e12_ablation.json`、`results/tables/e12_ablation.csv` 与两张消融曲线图。
- 在交接时点，real 第 1 点 `lambda_0p5` 已完成 18/18，第 2 点 `lambda_1p0` 正在训练。`feature_list.json` 中 `exp-012` 暂保留 `not_started`（表示尚未做收尾验收；为遵守 `single_active_feature` 不与其他进行中特性抢 `in_progress`），接手时请先检查日志是否完成且退出码为 0，再用 `e12_ablation.py --report` 或 `mise run exp:exp012:report` 校验报告并补齐 evidence 置 `passing`。
- **切勿同时启动第二个重负载训练**（14 物理核 CPU 当前由 exp-012 的 10 个 worker 占用），否则互相拖慢；也不要修改 `e4_real.yaml` 或 `protocol.py` 序列化行为导致正在读取协议的子进程协议哈希变化。

## 未验证 / 已知边界（不隐藏）

- `checkpoint.pt` 不入库且未随早期环境回传：本地 Tier B `results/runs/e4_real` 只有 2 个 `.pt`（结果 JSON 与 `per_seed` 完整），E8-c fake 本地有 18/18 个 `.pt`。新机器 `mise run exp:real --resume` 会对缺失 checkpoint 的 RL run 从 0 重训，跨机器/线程下重训轨迹与归档数值非逐位一致（详见 `docs/reproducibility.md` §7）。
- `mappo_norm` 仅有 fake 小预算 A/B，未做真实引擎 Tier B 对照；K 邻机数泛化维度显式裁剪；CUDA/GPU 性能对比未实测（本机无 GPU）。
- 剩余未完成功能共 7 项（除 docs-003 收尾提交外）：`exp-012`（后台训练）、`paper-002`（论文实验章节全量改真实结果+宏）、`paper-003`（附录复现清单）、`repro-001`（`mise run reproduce` 一键复现并在干净 git clone 实测）、`release-003`（干净状态检查与 rubric 自评）、`release-002`（v0.2.0 打 tag/GitHub Release/Zenodo）。

## 下一步最佳动作

1. 完成并提交 `docs-003`（本文件、`claude-progress.md`、`quality-document.md`、`docs/reproducibility.md`、`docs/experiment_runbook.md`、`AGENTS.md` 目录笔误修复、`pyproject.toml` compare 归属说明）。
2. 推进 `paper-002` 与 `paper-003`（不依赖 exp-012 完成；用 `results/tables` 与 E7/E8 JSON 生成宏/表格，全量替换 `main.tex` 剩余的 v0.1.0 旧数字与 `fontset`/摘要，更新 Threats to Validity 与附录复现清单，保持 `paper:build` `missing_chars=0`、`stats:verify` 通过）。
3. 轮询 `/tmp/exp012_run.log` 直至 `EXIT=0`，验收 `exp-012`（核对两维独立点、正式预算、3 训练种子、协议哈希与 real-vs-fake 差异解释）。
4. 实施 `repro-001`（`mise run reproduce` + 干净目录 `git clone` 实测）→ `release-003` → `release-002`。
   - **发布口径（用户已确认）**：自动执行 GitHub 合并/tag `v0.2.0`/Release 与附件上传；Zenodo 需要用户提供 `ZENODO_TOKEN`（提供一条命令的 Zenodo 归档方式），**在 Zenodo 归档与 DOI 回填完成前 `release-002` 不得标为 `passing`**。v0.1.0 的 tag、结果与归档文件不可覆盖或修改。

## 命令速查

- 标准启动：`mise run init`；标准验证：`mise run verify`；集成：`mise run test:integration`
- 实验与统计：`mise run exp:real`、`mise run exp:report`、`mise run stats:verify`、`mise run exp:exp012`
- 论文：`mise run paper:deps`、`mise run paper:build`（`paper:build` 内置数字一致性与 `missing_chars=0` 门禁）
- 运行手册：`docs/experiment_runbook.md`；复现指南：`docs/reproducibility.md`

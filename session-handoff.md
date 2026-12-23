# 会话交接（paper-003 刷新，2026-12-23 23:35）

> **最新状态（2026-12-24 02:10，`release-002` GitHub 发布完成后）**：`feature_list.json` 共 88 项，`passing` 87 项，`in_progress` 1 项（`release-002`）。`main` 与 `phase2-real-engine` 均指向 `4cf39a0`，tag `v0.2.0` 已推送，GitHub Release https://github.com/George-102/BlueSky-PettingZoo/releases/tag/v0.2.0 含 `bluesky-pettingzoo-0.2.0.tar.gz`（6129905 字节，sha256 `903292ea…`）；v0.1.0 tag/附件/DOI 未改动。
> **唯一剩余阻塞**：用户提供 `ZENODO_TOKEN`（`deposit:write`）后执行 `ZENODO_TOKEN=... mise run release:zenodo`（在既有概念 DOI 25473685 下创建新版本、回填 DOI 到 `CITATION.bib` / `README.md` / `docs/zenodo_doi.txt` / `results/zenodo_release_v0.2.0.json`），再 `mise run release:verify` 全 PASS 后将 `release-002` 置 `passing` 并 commit+push。**在 Zenodo 归档与 DOI 回填完成前不得标 passing，须向用户明确说明缺 token。**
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

## 当前后台任务

- 无重负载训练在跑：`exp-012` 与 Tier A 隔离验证均已结束并验收通过。CPU 已空载，如需补测本机 E3 吞吐可在此时进行（测后须重跑 `mise run exp:report` 与 `mise run paper:build`）。

## 未验证 / 已知边界（不隐藏）

- `checkpoint.pt` 不入库且未随早期环境回传：本地 Tier B `results/runs/e4_real` 只有 2 个 `.pt`（结果 JSON 与 `per_seed` 完整），E8-c fake 本地有 18/18 个 `.pt`。新机器 `mise run exp:real --resume` 会对缺失 checkpoint 的 RL run 从 0 重训，跨机器/线程下重训轨迹与归档数值非逐位一致（详见 `docs/reproducibility.md` §7）。
- `mappo_norm` 仅有 fake 小预算 A/B，未做真实引擎 Tier B 对照；K 邻机数泛化维度显式裁剪；CUDA/GPU 性能对比未实测（本机无 GPU）。
- `exp-012` 与 Tier B 均为 3 个独立训练种子，配对检验功效有限；报告与论文 E5.2/效度威胁节均如实声明。
- `release-002` 唯一未完成项为 Zenodo v0.2.0 归档与 DOI 回填（缺 `ZENODO_TOKEN`）；`mise run release:verify` 当前为 4 PASS / 1 FAIL（zenodo_doi）。`repro-001` 终验见 `docs/experiment_log.md` §18 与 `/tmp/bpz_final_clean.log`；`release-003` 清单与自评见 `clean-state-checklist.md` / `evaluator-rubric.md`。

## 下一步最佳动作

1. 用户提供 `ZENODO_TOKEN` 后执行 `ZENODO_TOKEN=... mise run release:zenodo`（一键在概念 DOI 25473685 下创建 v0.2.0 新版本并回填 DOI），再 `mise run release:verify` 全 PASS 后把 `release-002` 置 `passing` 并 commit+push。
   - **发布口径（用户已确认）**：GitHub 合并/tag `v0.2.0`/Release 与附件上传已自动完成；Zenodo 需 token，**在 Zenodo 归档与 DOI 回填完成前 `release-002` 不得标为 `passing`**。v0.1.0 的 tag、结果与归档文件保持未改动。

## 命令速查

- 标准启动：`mise run init`；标准验证：`mise run verify`；集成：`mise run test:integration`
- 实验与统计：`mise run exp:real`、`mise run exp:report`、`mise run stats:verify`、`mise run exp:exp012`
- 论文：`mise run paper:deps`、`mise run paper:build`（`paper:build` 内置数字一致性与 `missing_chars=0` 门禁）
- 运行手册：`docs/experiment_runbook.md`；复现指南：`docs/reproducibility.md`

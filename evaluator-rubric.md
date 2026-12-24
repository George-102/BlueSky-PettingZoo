# 评审评分表（release-003 自评，2026-12-24）

在实现完成后、正式验收前，用这张表做一次评审。

| 维度 | 问题 | 分数 (0-2) | 备注 |
| --- | --- | --- | --- |
| 正确性 | 实现出来的行为是否符合目标功能？ | 2 | 三层架构、PettingZoo Parallel API、真实引擎 Tier B/E7/E8/E12 实验、统计与图表、论文数字宏、复现清单与一键复现入口均按目标实现；跨进程 PPO 训练非逐位一致等边界在论文与文档中显式声明。 |
| 验证 | 要求的检查是否真的跑过，并留下证据？ | 2 | `mise run init`/`verify`、`stats:verify`、`paper:repro:check`、`paper:build`（missing_chars=0）、`exp:smoke`、`exp:exp012:report`、隔离 Tier A 复跑、干净 clone `mise run reproduce` 全部实跑并写入 `feature_list.json` 与 `docs/experiment_log.md` §17~19；TDD 先红后绿，门禁覆盖宏篡改、PDF 负号字形与协议哈希裁切。 |
| 范围纪律 | 这一轮是否基本保持在选定功能范围内？ | 2 | 按 `feature_list.json` 逐功能推进并单活跃特性约束；每功能独立 commit 推送 `origin/phase2-real-engine`，报告阶段两处校验修复均以 TDD 窄范围完成，未扩大到无关模块。 |
| 可靠性 | 结果是否能在重启或重跑后继续工作？ | 2 | 断点续训与 `--resume` 实测，`run_meta`/协议哈希门禁；最终提交 `b683976` 独立干净 clone 通过 `mise run reproduce` 与 `paper:build`，16 项确定性指标与归档基线逐项 0.0 差异，PDF 文本逐字一致。 |
| 可维护性 | 代码和文档是否清楚到足以交给下一轮会话？ | 2 | `AGENTS.md`、`mise.toml` 统一入口、`docs/experiment_runbook.md`、`docs/reproducibility.md`、`docs/experiment_log.md`、`claude-progress.md`、`session-handoff.md` 与论文附录 C 互相印证；Makefile 式脚本均为纯函数/确定性生成。 |
| 交接准备度 | 新会话是否能只靠仓库内工件继续推进？ | 2 | 工作树干净、1 项阻塞（Zenodo token）已明确记录；下一轮可按 `session-handoff.md` 直接执行 `mise run init` 并推进 `release-002`。 |

总分：12 / 12

## 结论

- **Accept**（针对当前阶段二科学代码仓库与复现能力；`release-002` 的 Zenodo 外部归档另按 token 阻塞处理）

## 后续动作

- 缺失的证据：仅 `release-002` 的 Zenodo v0.2.0 归档与 DOI 回填，需用户提供 `ZENODO_TOKEN`；拿到后执行一键 `ZENODO_TOKEN=... mise run release:zenodo` 并把 `release-002` 置为 `passing`。其余验证证据齐全。
- 必须补的修复：无阻塞性修复。已知边界（本地 Tier B `checkpoint.pt` 2/36、n=3 训练种子功效有限、无 GPU、E3 复测溯源 Python 3.12.16）已如实记录，可在后续版本增强。
- 下次复审触发条件：`release-002` 参数化发布完成且 Zenodo v0.2.0 DOI 回填后，执行 `mise run release:verify`（四项 PASS）并复核 v0.1.0 结果与归档未变。

> 后续更新（2026-12-24 15:05）：上述触发条件已满足——Zenodo v0.2.0 DOI `10.5281/zenodo.25591841` 已回填，`mise run release:verify` 五项全 PASS，v0.1.0 归档与 DOI 未改动，`feature_list.json` 88/88 全部 `passing`。

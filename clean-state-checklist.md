# 干净状态检查清单（release-003，2026-12-24 核验）

- [x] 标准启动路径 `mise run init` 仍然可用
  - 实测 `mise run init` 退出码 0：依赖同步 58 包、`mise run verify` 全绿（ruff All checks passed、mypy 71 源文件无问题、unit/api 232 项通过 / 1 skipped），耗时 46.85 s。
- [x] 标准验证路径 `mise run verify` 仍然可运行
  - 实测退出码 0；另 `mise run stats:verify`（987 宏、540 处正文引用、table 重算一致）、`mise run paper:repro:check`（12 协议、15 命令三向一致）、`mise run paper:build`（17 页 PDF、`missing_chars=0`）、`mise run reproduce` 与 `mise run exp:exp012:report` 均通过。
- [x] 当前进度已经记录到进度日志
  - `claude-progress.md` 含 Session 001~024 与当前已验证状态；`session-handoff.md` 已刷新至 `769962a`，明确剩余仅 `release-002` 及其 `ZENODO_TOKEN` 阻塞。
- [x] 功能状态真实反映了 passing 和未验证的边界
  - `feature_list.json` 共 88 项，86 项 `passing`、`in_progress` 0 项、2 项 `not_started`（`release-003` 本轮完成，`release-002` 待 Zenodo token）；未完成项与实际一致，未声明未跑过的验证。
- [x] 没有任何半成品步骤处于未记录状态
  - `exp-012` 与 Tier A 隔离验证均已结束并写入 `docs/experiment_log.md` §17/§19；`repro-001` 在最终提交 `b683976` 的干净 clone 实测通过并写入 §18；无后台训练进程。已知限制（本地 Tier B `checkpoint.pt` 2/36、n=3 训练种子功效、无 GPU、`mappo_norm` 仅 fake A/B、E3 复测溯源 Python 3.12.16）均在 `docs/reproducibility.md` §7、论文效度威胁节与 `session-handoff.md` 如实记录。
- [x] 下一轮会话无需人工修复即可继续
  - 分支 `phase2-real-engine` 已推送至 `origin/phase2-real-engine`（`769962a`）；干净 clone 复现与论文构建均通过；下一轮只需执行 `mise run init` 即可继续 `release-002`。

## 发布物完整性核验（v0.1.0 未改动）

| 项 | 实测结果 |
| --- | --- |
| tag `v0.1.0` | 附注标签对象 `7e64f560…` 指向 commit `391cfce`，远端 `ls-remote` 一致 |
| GitHub Release `v0.1.0` | 附件 `bluesky-pettingzoo-0.1.0.tar.gz` 存在，digest `sha256:0538f1ab293a82733976ae035161b9015f78624d85e29dd661a08ce95508533b`，大小 1747420 字节 |
| Zenodo DOI | `10.5281/zenodo.25473685`（`CITATION.bib`、`results/zenodo_release.json`、`docs/zenodo_doi.txt` 均保留，未覆盖） |
| 论文与结果 | `paper/cas-dc/main.pdf` 17 页 `missing_chars=0`；`results/*.json` 与 `results/tables/` 由脚本从原始结果重算一致 |

## 后续更新（2026-12-24 15:05，release-002 完成）

上述清单在 `release-003` 时点（86/88 passing）如实记录；随后 `release-002` 已收尾：Zenodo v0.2.0 DOI `10.5281/zenodo.25591841` 发布并回填，GitHub Release `v0.2.0` 与 `mise run release:verify` 五项全 PASS，`feature_list.json` 现为 **88/88 passing、`in_progress` 0 项**，v0.1.0 发布物仍未改动。

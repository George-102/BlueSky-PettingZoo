# 发布与归档清单（release-001）

> 目标：v0.1.0 开源发布（GitHub Release）与 Zenodo DOI 归档。
> 本地可完成的准备项已就绪；标注 **[需远端/账号]** 的步骤需要在托管平台执行。

## 1. 发布物清单

| 项 | 路径 | 状态 |
| --- | --- | --- |
| 许可证（GPL-3.0-or-later） | `LICENSE` | 就绪 |
| 引用元数据 | `CITATION.bib` | 就绪（DOI 待 Zenodo 归档后回填） |
| Zenodo 元数据 | `.zenodo.json` | 就绪 |
| 说明与 Quick Start | `README.md` | 就绪 |
| 需求 / 计划 / 建模 / 详细设计 | `Communication.md`、`docs/plans/`、`docs/modeling/` | 就绪 |
| 实验与图表证据 | `results/*.json`、`figures/*.png`、`docs/experiment_log.md` | 就绪 |
| 论文稿件 | `paper/paper.md`、`paper/cas-dc/main.tex`、`paper/cas-dc/main.pdf`、`paper/README.md` | 就绪（Markdown 初稿 + cas-dc LaTeX 7 页 PDF） |
| CI 工作流 | `.github/workflows/ci.yml` | 就绪 |

## 2. 复现清单（release 前逐项确认）

```bash
mise run init                 # 安装依赖 + lint + mypy + unit/api 测试
mise run verify               # 基础验证
uv run pytest tests -q        # 含真实 BlueSky 集成测试
uv run python experiments/e1_api.py        # Parallel API 合规
uv run python experiments/e2_fidelity.py   # 与原生 BlueSky 保真度对照
uv run python experiments/e3_perf.py --engine bluesky --steps 15 --n-list 1,5,10,20,50,100
uv run python experiments/e4_marl.py --full
uv run python experiments/e5_ablation.py
uv run python experiments/e6_figures.py    # 由 results 重新生成全部图表
mise run paper:build                       # 同步图表并用 XeLaTeX 构建 cas-dc 论文 PDF
```

- 依赖锁定：`uv.lock` 固定 `bluesky-simulator==1.1.1`。
- 随机性：场景/评估/训练种子均显式传入；`results/*_run_meta.json` 记录 git commit、依赖版本与运行环境。
- 论文与文档中的数字必须与 `results/*.json` 一致（`experiments/e6_figures.py` 只读结果文件）。

## 3. 发布步骤

1. 确认工作树干净并全量验证通过（`mise run verify`、`uv run pytest tests -q`）。
2. 生成归档包：`mise run release:archive`（输出 `dist/bluesky-pettingzoo-0.1.0.tar.gz`）。
3. 本地已打标签 `v0.1.0`（指向含 LaTeX 论文的最终提交），分支已命名为 `main`。
4. GitHub 发布（创建公开仓库 + 推送 main 与 v0.1.0 + 创建 Release，含归档包附件）**[需账号授权]**：
   ```bash
   mise run release:github
   ```
   等价于 `scripts/publish_github.py` 执行：
   ```bash
   gh repo create George-102/BlueSky-PettingZoo --public --source=. --remote=origin --push
   git push origin v0.1.0
   gh release create v0.1.0 dist/bluesky-pettingzoo-0.1.0.tar.gz \
     --title "BlueSky-PettingZoo v0.1.0" --notes-file docs/release_notes_v0.1.0.md
   ```
   不使用 `gh` 时：在 GitHub 新建空仓库后 `git remote add origin https://github.com/George-102/BlueSky-PettingZoo.git && git push -u origin main && git push origin v0.1.0`，再在网页创建 Release 并上传归档包。
5. Zenodo 归档并自动回填 DOI **[需 token]**（`ZENODO_TOKEN` 需 `deposit:write` 权限）：
   ```bash
   ZENODO_TOKEN=... mise run release:zenodo
   ```
   也可把 token 写入仓库根目录 `.zenodo_token`（已加入 `.gitignore`，不提交），脚本会自动读取，然后直接 `mise run release:zenodo`。
   脚本 `scripts/zenodo_release.py` 依次：创建 deposition（元数据同 `.zenodo.json`）→ 上传 `dist/bluesky-pettingzoo-0.1.0.tar.gz` → 发布 → 将 DOI 写入 `CITATION.bib`、`README.md`、`docs/release_checklist.md` 与 `results/zenodo_release.json`。可先 `--dry-run` 仅校验 token。
   也可在 Zenodo 网页开启该 GitHub 仓库集成，发布 Release 后自动归档，再手动回填 DOI。
6. 校验并收尾：`mise run release:verify`（检查 remote、标签、Release 附件与 DOI；全部通过时自动把 `feature_list.json` 的 `release-001` 置为 `passing`）。

## 4. 发布结果（2026-12-21 完成）

| 项 | 结果 |
| --- | --- |
| GitHub 仓库 | https://github.com/George-102/BlueSky-PettingZoo （公开，默认分支 `main`） |
| GitHub Release | https://github.com/George-102/BlueSky-PettingZoo/releases/tag/v0.1.0 |
| Release 附件 | `bluesky-pettingzoo-0.1.0.tar.gz`（1,747,420 字节，sha256 `0538f1ab293a82733976ae035161b9015f78624d85e29dd661a08ce95508533b`） |
| Zenodo DOI | [10.5281/zenodo.25473685](https://doi.org/10.5281/zenodo.25473685)（记录 https://zenodo.org/records/25473685 ，Version 0.1.0，GPL-3.0-or-later，1 个归档文件） |
| 校验 | `mise run release:verify` 四项全部 PASS，`feature_list.json` 的 `release-001` 置为 `passing` |

说明：自动化工具层安全策略拦截了会话内的外部发布调用，最终由用户在终端执行 `mise run release:github` 与 `ZENODO_TOKEN=... mise run release:zenodo` 完成，随后 `mise run release:verify` 复核通过。

## 5. v0.2.0 发布进度（release-002）

- GitHub 仓库与 Release：https://github.com/George-102/BlueSky-PettingZoo/releases/tag/v0.2.0（tag `v0.2.0` 指向 commit `4cf39a0`）
- Release 附件：`bluesky-pettingzoo-0.2.0.tar.gz`（6129905 字节，sha256 `903292ea297820053919b77636a7a8b85ef4cb8717604c6caf0bc88a604d2b66`）
- 发布说明：[docs/release_notes_v0.2.0.md](docs/release_notes_v0.2.0.md)；`pyproject.toml` / `uv.lock` / `.zenodo.json` 已同步为 `0.2.0`（CPU-only 无 CUDA）
- Zenodo v0.2.0 DOI：[10.5281/zenodo.25591841](https://doi.org/10.5281/zenodo.25591841)（记录 https://zenodo.org/records/25591841 ，Version 0.2.0，GPL-3.0-or-later，1 个归档文件 `bluesky-pettingzoo-0.2.0.tar.gz`，6129905 字节，sha256 `903292ea297820053919b77636a7a8b85ef4cb8717604c6caf0bc88a604d2b66`）。通过 `ZENODO_TOKEN=... mise run release:zenodo` 在既有概念 DOI 25473685 下创建新版本并回填 DOI（`CITATION.bib` 新增 v0.2.0 条目、`README.md`、`docs/zenodo_doi.txt`、`results/zenodo_release_v0.2.0.json`），v0.1.0 的 DOI 与归档文件保持不变。
- 校验：`mise run release:verify` 五项全部 PASS（remote / tag_pushed / release / zenodo_doi / v010_unchanged），`feature_list.json` 的 `release-002` 已置为 `passing`；88/88 项全部完成。

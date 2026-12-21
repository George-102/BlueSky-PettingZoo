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
4. 创建远端并推送 **[需账号授权]**：
   ```bash
   gh repo create George-102/BlueSky-PettingZoo --public --source=. --remote=origin --push \
     --description "PettingZoo Parallel API compliant aircraft-centric multi-agent ATM simulation platform built on BlueSky"
   git push origin v0.1.0
   ```
   或不使用 `gh`：在 GitHub 新建空仓库后
   ```bash
   git remote add origin https://github.com/George-102/BlueSky-PettingZoo.git
   git push -u origin main
   git push origin v0.1.0
   ```
5. 创建 GitHub Release **[需账号授权]**：
   ```bash
   gh release create v0.1.0 dist/bluesky-pettingzoo-0.1.0.tar.gz \
     --title "BlueSky-PettingZoo v0.1.0" --notes-file docs/release_notes_v0.1.0.md
   ```
6. Zenodo 归档 **[需账号]**：在 Zenodo 开启该 GitHub 仓库集成后，发布/同步 Release 自动归档（元数据取 `.zenodo.json`），或手动上传归档包。
7. 将 Zenodo 分配的 DOI 写入 `CITATION.bib`（`doi` 与 `url` 字段）、`README.md` 引用段与 `.zenodo.json`，并提交。

## 4. 已知外部阻塞

- 当前仓库未配置 git remote；`gh` 已登录账号 `George-102`，但创建公开仓库的外部操作被安全策略拦截，需要用户授权或在终端手动执行步骤 4~5。
- 本机无 Zenodo 凭据（无 token / `~/.config/zenodo.ini`），步骤 6~7 需用户在 Zenodo 网页开启集成或提供 API token。
- 本地已完成：许可证、引用元数据、Zenodo 元数据、发布说明、归档脚本、论文 LaTeX/PDF、复现清单与全量验证。

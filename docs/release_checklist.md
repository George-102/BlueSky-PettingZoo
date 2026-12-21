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
3. 打标签并推送 **[需远端/账号]**：
   ```bash
   git tag -a v0.1.0 -m "BlueSky-PettingZoo v0.1.0"
   git push origin main --tags
   ```
4. 创建 GitHub Release **[需远端/账号]**：使用 `dist/bluesky-pettingzoo-0.1.0.tar.gz` 作为附件，正文引用 `docs/reproducibility.md` 与 `docs/experiment_log.md`。
5. Zenodo 归档 **[需账号]**：在 Zenodo 开启 GitHub 仓库集成后发布 Release 自动归档，或手动上传归档包（元数据取 `.zenodo.json`）。
6. 将 Zenodo 分配的 DOI 写入 `CITATION.bib`（`doi` 字段与 `url`）与 `README.md` 引用段，并提交。

## 4. 已知外部阻塞

- 当前仓库未配置 git remote，且无 GitHub / Zenodo 账号授权；步骤 3~6 需在配置远端并登录后进行。
- 本地已完成：许可证、引用元数据、Zenodo 元数据、归档脚本、复现清单与全量验证。

# 论文稿件说明

- `paper.md`：中文初稿（结构遵循实施计划 §7，Elsevier CAS 系论文骨架）。
- 所有图表位于 `figures/`，由 `experiments/e6_figures.py` 从 `results/*.json` 生成。
- 当前 E4/E5 数字来自快速模式（`experiments/e4_marl.py`、`experiments/e5_ablation.py` 默认参数）；正式投稿前运行 `--full` 并同步更新正文与表格。
- 参考文献需按目标期刊模板与出现顺序整理；BlueSky-Gym 文献条目需核对正式发表信息。
- 转换为 LaTeX（cas-dc）时注意 XeLaTeX + T1 fontenc 下数学负号的渲染问题。

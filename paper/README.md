# 论文稿件说明

- `paper.md`：中文初稿（Markdown，结构遵循实施计划 §7，Elsevier CAS 系论文骨架）。
- `cas-dc/main.tex`：Elsevier CAS 双栏（`cas-dc`）LaTeX 稿件；`cas-dc/main.pdf` 为编译产物（7 页）。
- 编译：`mise run paper:build`（先同步 `figures/*.png` 到 `paper/cas-dc/figures/`，再用 XeLaTeX 连续编译两遍；需要 MiKTeX/TeX Live 的 `cas-dc` 与 `ctex`）。直接命令：`cd paper/cas-dc && xelatex main.tex && xelatex main.tex`。
- 所有图表位于 `figures/`，由 `experiments/e6_figures.py` 从 `results/*.json` 生成；E4 图按（场景，方法）聚合 5 个训练种子。
- E4 数字来自 `experiments/e4_marl.py --full` 完整模式（Crossing/Dense 16384 步，Merging 32768 步；5 训练种子 × 20 评估种子）；E5 中奖励共享 λ 为 2048 步短预算结果，其余维度为规则基线消融。
- 排版注意：`cas-dc` 数学字体缺 `\times` 字形（XeLaTeX 报 `^^9d` 缺失），稿件中乘法统一写作 `×`；长代码标识符用 `\allowbreak{}` 断行；宽表格用 `\resizebox` 收进栏宽。
- 参考文献需按目标期刊模板与出现顺序整理；BlueSky-Gym 文献条目需核对正式发表信息。

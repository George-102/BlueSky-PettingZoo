# 论文稿件说明

- `paper.md`：中文初稿（结构遵循实施计划 §7，Elsevier CAS 系论文骨架）。
- 所有图表位于 `figures/`，由 `experiments/e6_figures.py` 从 `results/*.json` 生成。
- E4 数字来自 `experiments/e4_marl.py --full` 完整模式（Crossing/Dense 16384 步，Merging 32768 步；5 训练种子 × 20 评估种子）；E5 中奖励共享 λ 为 2048 步短预算结果，其余维度为规则基线消融。
- 参考文献需按目标期刊模板与出现顺序整理；BlueSky-Gym 文献条目需核对正式发表信息。
- 转换为 LaTeX（cas-dc）时注意 XeLaTeX + T1 fontenc 下数学负号的渲染问题。

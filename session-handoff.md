# 会话交接

## 当前已验证

- 现在明确可用的部分：环境核心、BlueSky/Fake 引擎、观测/动作/奖励/终止、三类场景、记录/重放/评估、Random/Rule 基线、IPPO/MAPPO 训练器（已收敛验证）、多进程采样器、E1~E6 脚本
- 这轮实际跑过的验证：`uv run pytest tests -q` 78 项通过；`mise run verify` 通过；E1/E2/E4/E5/E6 已重新运行并落盘 results/ 与 figures/

## 本轮改动

- 新增了哪些代码或行为：`PPOTrainer.reward_scale`、`run_training` 种子递增、GAE termination 截断修复、奖励默认尺度重平衡、E4 `--scenarios/--methods/--merge-results/--out`、`mise run release:archive`
- 基础设施或 harness 发生了哪些变化：`.zenodo.json`、`docs/release_checklist.md`、`docs/decisions.md` 修订记录、建模文档 §4.11/§5 更新、4 个新回归测试

## 仍损坏或未验证

- 已知缺陷：无已知失败测试
- 未验证路径：release-001 的 GitHub Release 与 Zenodo DOI（需远端与账号）；MAPPO 集中式 Critic 状态归一化尚未实现
- 下一轮会话需要注意的风险：E4 全量约 1 小时，可用 `--scenarios/--methods` 增量重跑；论文仍为 Markdown 初稿

## 下一步最佳动作

- 最高优先级未完成功能：`release-001`（in_progress，仅剩用户终端执行外部发布）
- 为什么它是下一步：其余 55 项均已 passing；本地发布物、论文 LaTeX/PDF、发布脚本均已就绪，工具层安全策略拦截外部调用
- 什么结果才算 passing：用户执行 `mise run release:github` 与 `ZENODO_TOKEN=... mise run release:zenodo` 后，仓库 URL 与 DOI 回填到 CITATION.bib/README/checklist，release-001 置 passing
- 这一步中哪些东西不要动：环境核心语义、动作掩码格式、StateSnapshot 字段、奖励默认尺度（如需改动须同步 modeling 文档与 E4/E5 结果）

## 命令

- 启动命令：`mise run init`
- 验证命令：`mise run verify`；`uv run pytest tests -q`
- 定向调试命令：`uv run python experiments/e4_marl.py --full --scenarios merging --methods ippo --out results/x.json`；`uv run pytest tests/unit -q`
- 归档命令：`mise run release:archive`；论文：`mise run paper:build`；发布：`mise run release:github`、`mise run release:zenodo`

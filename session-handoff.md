# 会话交接

## 当前已验证

- 现在明确可用的部分：环境核心、BlueSky/Fake 引擎、观测/动作/奖励/终止、三类场景、记录/重放/评估、Random/Rule 基线、IPPO/MAPPO 训练器、多进程采样器、E1~E6 脚本
- 这轮实际跑过的验证：`mise run verify` 通过；`uv run pytest tests -q` 69 项通过；E1~E6 已运行并落盘 results/ 与 figures/

## 本轮改动

- 新增了哪些代码或行为：完整 `src/bluesky_pettingzoo` 实现、`tests/` 单元/API/集成测试、`experiments/` E1~E6、`scripts/` 探针与对照脚本
- 基础设施或 harness 发生了哪些变化：mise.toml（Python 任务）、pyproject.toml + uv.lock、CI 工作流、GPL-3.0 LICENSE

## 仍损坏或未验证

- 已知缺陷：无已知失败测试；E4/E5 快速模式结果未证明 RL 收敛
- 未验证路径：`experiments/e4_marl.py --full`、`experiments/e5_ablation.py` 完整模式、100 架以上规模
- 下一轮会话需要注意的风险：正式实验耗时较长；论文数字必须用完整模式结果替换后再定稿

## 下一步最佳动作

- 最高优先级未完成功能：`marl-004`（IPPO/MAPPO 收敛验证，in_progress）
- 为什么它是下一步：其余核心模块均已 passing；论文与基准需要正式收敛结果
- 什么结果才算 passing：`e4_marl.py --full` 完成，IPPO/MAPPO 回报显著优于 Random 并收敛，论文与实验日志同步更新
- 这一步中哪些东西不要动：环境核心语义、动作掩码格式、StateSnapshot 字段（如需改动须同步 modeling 文档）

## 命令

- 启动命令：`mise run init`
- 验证命令：`mise run verify`；`uv run pytest tests -q`
- 定向调试命令：`uv run python experiments/e4_marl.py`；`uv run pytest tests/unit -q`

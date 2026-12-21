# BlueSky-PettingZoo v0.1.0

首个公开版本：基于 BlueSky 的飞机中心化多智能体空中交通管理（ATM）仿真平台，符合 PettingZoo Parallel API。

## 亮点

- **三层解耦架构**：唯一 `import bluesky` 的引擎适配层（`BlueSkyAdapter` / `FakeEngine`）、环境核心（`BlueSkyParallelEnv` / `SimClock` / `EventBus` / `AgentManager`）、研究层（场景、基线、MARL、评估记录）。
- **PettingZoo 合规**：严格动态 Agent 模式与槽位模式均通过 `parallel_api_test(num_cycles=120)`，无警告；AEC 互转冒烟通过（E1）。
- **仿真保真**：与原生 BlueSky 在 1/5/10 s 决策间隔下位置/高度/速度/航向误差均为 0.0（E2）。
- **性能基线**：真实 BlueSky 引擎 N=1..100，约 3 env steps/s（100 架时 3.10 env steps/s，154.9 sim steps/s）（E3）。
- **完整 MARL 基准**（E4，5 训练种子 × 20 评估种子）：IPPO 完成率 0.99 / 0.89 / 0.93（Crossing / Merging / Dense），平均回报 181.61 / 150.62 / 372.65，零碰撞，显著优于 Random；MAPPO 完成率 0.84 / 0.58 / 0.76。
- **可复现**：场景指纹、动作日志与确定性重放、`run_meta.json`、YAML 场景规格与校验、`uv.lock` 锁定 `bluesky-simulator==1.1.1`。
- **文档与论文**：README、`docs/api.md`、`docs/scenarios.md`、`docs/architecture.md`、`docs/reproducibility.md`、`docs/experiment_log.md`、`docs/perf_baseline.md`、`docs/decisions.md`、`paper/paper.md`、`paper/cas-dc/main.tex`（7 页 PDF）。

## 验证

- `mise run verify`：ruff、mypy（62 文件）、unit + API 测试通过
- `uv run pytest tests -q`：78 项通过（含真实 BlueSky 集成测试）
- 实验：E1 合规、E2 保真、E3 性能（N=1..100）、E4 MARL 完整基准、E5 消融；图表由 `experiments/e6_figures.py` 从 `results/*.json` 生成

## 快速开始

```bash
mise run init
mise run verify
uv run pytest tests -q
uv run python experiments/e1_api.py
mise run paper:build
```

## 许可证

GPL-3.0-or-later（BlueSky 本身为 GPL-3.0，本平台直接 `import bluesky`）。

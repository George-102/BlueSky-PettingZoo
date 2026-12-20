# 性能基线（Performance Baseline）

> 首次基线在 M1 阶段记录；后续里程碑对比使用同一脚本 `experiments/e3_perf.py`。

## 基线（2026-12-20，FakeEngine 与真实 BlueSky）

| 引擎 | N | env steps/s | sim steps/s | step 延迟 p50 (ms) | step 延迟 p95 (ms) |
| --- | --- | --- | --- | --- | --- |
| bluesky | 1 | 3.49 | 174.5 | 291.0 | 348.9 |
| bluesky | 5 | 3.10 | 154.9 | 313.8 | 387.0 |
| bluesky | 10 | 3.01 | 150.5 | 329.6 | 380.8 |
| bluesky | 20 | 2.94 | 147.2 | 334.1 | 425.8 |
| bluesky | 50 | 2.93 | 146.4 | 351.7 | 380.2 |
| bluesky | 100 | 3.10 | 154.9 | 323.0 | 386.7 |

配置：Dense 场景，`dt_sim=0.1 s`，`decision_interval=5 s`，每 env step 50 个子步，RandomPolicy，15 个 env step。

说明：

- 延迟主要来自 BlueSky 内部子步推进；平台侧（观测/奖励/终止/记录关闭）随 N 增长平缓。
- 若需更高吞吐，可减小 `decision_interval / dt_sim` 比值或使用多进程并行（每进程一个引擎实例）。
- 复测命令：`uv run python experiments/e3_perf.py --engine bluesky --steps 15 --n-list 1,5,10,20,50`

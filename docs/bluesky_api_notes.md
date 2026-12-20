# BlueSky 无界面 API 事实（M0 探针产出）

> 对应版本：`bluesky-simulator==1.1.1`；探针脚本：`scripts/spike_headless.py`、`scripts/spike_isolation.py`；契约测试：`tests/integration/test_spike_contract.py`。

## 1. 初始化与重置

- 无界面初始化：`import bluesky as bs; bs.init(mode="sim", detached=True)`。
- 初始化后 `bs.traf`、`bs.sim`、`bs.stack`、`bs.ref`、`bs.navdb` 为模块级对象。
- 重置：`bs.sim.reset()`：清空交通、`simt = 0`、`simtime` 归零、状态回到 `bs.INIT`；重置后 `simdt` 回到 `settings.simdt`（0.05 s），需重新设置步长。

## 2. 时间推进

- 设置步长：`from bluesky.core import simtime; simtime.setdt(dt)`，并同步 `bs.sim.simdt = dt`。
- 推进：`bs.sim.step()` 推进一个 `simtime._clock.dt`；首次在 `bs.INIT` 且 `ntraf > 0` 时自动进入 `bs.OP` 并推进。
- `bs.sim.step(dt_increment)` 的参数是实时补偿时间，不是步长，禁止用于改步长。

## 3. 飞机创建与状态

- 创建：`bs.traf.cre(acid, actype, aclat, aclon, achdg, acalt, acspd)`；`acalt` 单位 m，`acspd` 为 CAS（m/s，内部 `vcasormach` 解释）。
- 状态数组：`lat`/`lon`（deg）、`alt`（m）、`hdg`/`trk`（deg）、`tas`/`gs`（m/s）、`vs`（m/s，上升为正）、`selspd`（CAS m/s）、`selalt`（m）、`selvs`（m/s）、`swlnav`/`swvnav`（bool）。
- 删除：`bs.traf.delete(idx)`。

## 4. 指令

- 航向：`bs.traf.ap.selhdgcmd(idx, hdg_deg)`（置 `swlnav=False`，按转弯率逐步转向）。
- 速度：`bs.traf.ap.selspdcmd(idx, cas_mps)`（CAS，单位 m/s；置 `swvnavspd=False`）。
- 高度/垂直：`bs.traf.ap.selaltcmd(idx, alt_m, vspd_mps)` 或直接设置 `bs.traf.selalt` / `bs.traf.selvs` / `bs.traf.swvnav`。垂直速度方向由目标高度与当前高度之差决定，`selvs` 只提供速率大小；保持平飞时令 `selalt = 当前 alt`、`selvs = 0`。

## 5. 事件

BlueSky 不直接提供离场/任务完成/碰撞事件流；由适配层在 `advance(dt)` 后基于位置、航点到达与碰撞阈值合成 `AircraftLeft`、`TaskCompleted`、`CollisionDetected`。`AircraftEntered` 由环境按进入计划创建飞机时产生。

## 6. 全局单例与清理

- `bs.traf` / `bs.sim` 为模块级全局对象，同进程内第二次 `bs.init()` 会重建并覆盖全局状态；两个适配器实例无法隔离。
- 因此 D1 采用**单进程单实例 + 多进程并行**：`EngineLifecycle` 阻止同进程创建第二个活动 `BlueSkyAdapter`；跨进程测试（`scripts/spike_isolation.py`）显示相同输入结果逐位一致。
- 清理：`bs.sim.reset()` 清空交通与时钟；`BlueSkyAdapter.close()` 调用 `reset` 并释放单实例标记。

## 7. 已知限制

- 未安装 `RTree` 时 `areafilter` 的相交与最近查询不可用（不影响核心功能）。
- BADA 性能模型未随包提供，默认使用 OpenAP/legacy 模型；平台通过 `PerformanceLimits` 统一约束性能边界。

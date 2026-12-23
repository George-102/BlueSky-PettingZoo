# 质量文档

每个产品领域和架构层的质量快照。

**更新时机：** 每轮重要会话结束后，或开始新一阶段工作前。

**评级标准：** A 验证全部通过且架构干净；B 验证通过但有少量缺口；C 部分可用；D 不可用。

---

## 产品领域

| 领域 | 评级 | 验证状态 | Agent 可读性 | 测试稳定性 | 关键缺口 | 上次更新 |
|------|------|---------|-------------|-----------|---------|---------|
| 环境接口与生命周期 | A | 单元 + parallel_api_test 通过 | 高 | 稳定 | 无 | 2026-12-20 |
| 观测与动作 | A | 单元测试通过 | 高 | 稳定 | 连续动作空间未实现（P1） | 2026-12-20 |
| 奖励与终止 | A | 单元 + 场景测试通过 | 高 | 稳定 | 无 | 2026-12-20 |
| 场景套件 | A | 种子复现/YAML/校验测试通过 | 高 | 稳定 | 复杂空域约束预留未实现（P2） | 2026-12-20 |
| 记录与评估 | A | 单元测试 + 导出验证通过 | 高 | 稳定 | 无 | 2026-12-20 |
| MARL 训练 | A（真实口径有统计功效限制） | 真实引擎 Tier B（`e4_real.json`，36/36 完成，3 训练种子 × 10 评估种子）：IPPO 完成率 0.842/0.683/0.940，MAPPO 0.533/0.358/0.510，Rule 1.000/0.950/0.730（三者均按 crossing/merging/dense 顺序），所有方法零碰撞；协议哈希 `335ab982…` 校验通过 | 高 | 稳定 | n=3 训练种子 Wilcoxon 最小 p=0.25 无显著项；MAPPO 回报为负且弱于 IPPO；`mappo_norm` 未做真实引擎 Tier B 对照；跨机器训练非逐位一致 | 2026-12-23 |
| 保真度、泛化与性能 | A | E2 误差 0；E8-a/b crossing RMSE ~1e-9 m、merging/parallel 最大约 17.46 m、终止一致率 1.0；E7 四维度完成；E8-c 18/18 完成；E3 Linux 复测 N=1 约 6.03 env steps/s | 高 | 稳定 | 性能受 BlueSky 子步限制；Rule 在 crossing 真实口径下优于 IPPO（v0.1.0 结论不可迁移） | 2026-12-23 |

## 架构层

| 层级 | 评级 | 边界执行 | Agent 可读性 | 关键缺口 | 上次更新 |
|------|------|---------|-------------|---------|---------|
| 引擎适配层 `bluesky_adapter` | A | 唯一 import bluesky（边界测试守卫） | 高 | 仅验证 1.1.1 版本 | 2026-12-20 |
| 环境核心 `core` / `agents` | A | 不依赖 bluesky；组件经 ComponentRegistry 注入 | 高 | 无 | 2026-12-20 |
| 语义组件（obs/actions/rewards/termination） | A | 只读 StateSnapshot | 高 | 无 | 2026-12-20 |
| 研究层（scenarios/baselines/marl/evaluation/recording） | A | 通过协议与核心交互；IPPO/MAPPO 真实引擎训练验证；`jitter_scale` 默认 1.0 不改指纹 | 高 | `TrajectorySampler` 已接入 `sampler_workers`（默认 1，多进程采样加速比 <1 不作主路径）；邻机数 K 泛化裁剪 | 2026-12-23 |

## 变更历史

### 2026-12-20

- 变更内容：完成平台核心、适配层、组件、场景、记录评估、基线、MARL、实验脚本与文档；53/56 任务 passing
- 提升：从仅有文档/模板到可运行、可测试、可复现的实验平台
- 下降：无
- 新发现的缺口：MAPPO 状态归一化、投稿前参考文献核对
- 已关闭的缺口：建模 UML 语法与语义问题、API 合规、保真度对照、性能基线、MARL 收敛验证、E4/E5 完整实验、论文 LaTeX 排版、GitHub Release 与 Zenodo DOI 归档

### 2026-12-23（阶段二真实引擎落地与 docs-003 刷新）

- 验证闭环：Tier B（exp-006）36/36 完成；`stats-001` 收紧为训练种子 stage1 配对 + Holm + 效应量；`stats-002` 报表/论文前置协议门禁；`stats-003` 11 张必需图严格生成、PNG 字节可复现并同步论文目录；`stats-004` 421 个 `\Bpz` 数字宏与 `stats:verify` 全链路校验；`exp-007`（E7）、`exp-011`（E8-c）完成；`infra-004` 用户态 TinyTeX 一键环境与 `missing_chars=0` 门禁落地；`docs-005` 建模/架构/决策回写。
- 发布一致性：`release-001` 已复核为 `passing`（tag `v0.1.0` → `391cfce`，GitHub Release 与 Zenodo DOI `10.5281/zenodo.25473685` 四项 PASS），与 `feature_list.json` 一致。
- 新发现与显式记录的边界：真实引擎上 Rule 基线在 crossing 优于 IPPO（与 v0.1.0 FakeEngine 结论反转）；跨机器/线程 RL 训练非逐位一致；本地仅保留 2/36 个 Tier B `checkpoint.pt`（结果 JSON 完整），重跑需补齐 checkpoint；`exp-012` 正式消融训练在后台执行中，尚未验收。


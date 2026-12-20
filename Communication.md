# BlueSky-PettingZoo

## 系统目标与需求说明书（Project Goal & System Requirements）

**项目名称：** BlueSky-PettingZoo
**项目类型：** 多智能体空中交通仿真平台
**研究方向：** Multi-Agent Air Traffic Management Simulation
**核心技术：** BlueSky、PettingZoo、Gymnasium、Multi-Agent Reinforcement Learning
**目标成果：** 一个开源、可扩展、可复现的飞机中心化多智能体仿真平台，以及一篇以仿真系统设计和实验验证为核心的学术论文。

文档版本：V1.0

# 1. 项目背景与研究动机（Background & Motivation）

空中交通管理（Air Traffic Management，ATM）是一个具有高度动态性、复杂交互性和安全约束的决策问题。

随着航空交通量增长以及无人机、城市空中交通（UAM）等新型航空活动的发展，传统集中式空中交通管理方式面临着越来越复杂的决策需求。

多智能体强化学习（Multi-Agent Reinforcement Learning，MARL）为研究分布式、协同式和自主化的空中交通管理提供了新的技术路线。

然而，现有空中交通仿真工具主要面向航空交通动力学仿真和传统空管研究。研究人员仍然需要自行处理以下问题：

1. 如何将仿真中的飞机映射为独立的决策智能体？
2. 如何处理飞机动态进入和离开仿真空域的情况？
3. 如何实现多个智能体的同步决策与仿真推进？
4. 如何为不同智能体提供标准化的观察空间、动作空间和奖励机制？
5. 如何构建具有不同交通密度和复杂程度的多智能体仿真场景？
6. 如何确保不同 MARL 算法能够在相同的仿真条件下进行公平比较？
7. 如何验证仿真平台的正确性、性能、可扩展性和实验可复现性？

本项目计划以 BlueSky 作为底层空中交通仿真引擎，以 PettingZoo 作为多智能体环境接口标准，构建一个面向 ATM 研究的标准化多智能体仿真平台。

# 2. 项目总体目标（Project Objectives）

## 2.1 核心目标

开发一个基于 BlueSky 的飞机中心化（Aircraft-centric）多智能体仿真平台，使仿真环境中的每架活动飞机都能够被抽象为一个独立的 Agent。

每个 Agent 根据自身飞行状态、周围交通状况以及飞行任务信息，独立获得观察、执行决策，并通过 BlueSky 完成对应的飞行控制。

多个 Agent 在共享的空域环境中并行决策，通过交互形成复杂的多智能体行为。

平台应当提供标准化的环境接口、可配置的仿真任务、可复现的实验场景以及统一的性能评价体系。

## 2.2 项目最终需要实现的能力

整个系统必须实现以下能力：

1. **Multi-Agent Modeling：** 将 BlueSky 中的飞机映射为独立的多智能体决策实体。
2. **Synchronized Simulation：** 支持多个 Agent 在统一仿真时间下同步决策和执行动作。
3. **Dynamic Agent Management：** 支持飞机动态进入、离开和终止，并正确维护 Agent 生命周期。
4. **Standardized RL Interface：** 提供符合 PettingZoo Parallel API 的标准化环境接口。
5. **Flexible Environment Configuration：** 支持可配置的观察、动作、奖励及交通场景。
6. **Benchmark Scenarios：** 提供具有不同复杂程度的 ATM 多智能体基准任务。
7. **MARL Integration：** 支持主流 MARL 算法的训练和评估。
8. **Reproducible Experiments：** 支持实验参数、随机种子、飞行轨迹及结果的记录和复现。
9. **Performance Evaluation：** 能够评价仿真正确性、运行性能、可扩展性和算法表现。

## 2.3 研究问题

本项目重点回答以下研究问题：

**RQ1：** 如何基于 BlueSky 建立符合 PettingZoo 标准的飞机中心化多智能体仿真环境？

**RQ2：** 如何在动态飞机流量条件下，实现 Agent 生命周期管理、同步决策和稳定的多智能体交互？

**RQ3：** 所构建的平台是否能够保持底层 BlueSky 的仿真行为，并支持不同规模的多智能体实验？

**RQ4：** 所构建的平台是否能够支持不同 MARL 算法开展可复现、可比较的空中交通管理实验？

# 3. 核心建模原则（Core Modeling Principles）

## 3.1 Aircraft-centric Agent Model

本项目采用飞机中心化的智能体建模方式。

基本原则：

**一架物理飞机对应一个独立的活动 Agent。**

需要区分两个概念：

- Aircraft：BlueSky 中实际参与飞行仿真的物理航空器对象。
- Agent：代表该航空器进行自主决策的逻辑智能体。

两者之间建立一对一映射关系。

每个 Agent 独立完成以下工作：

1. 获取自身飞行状态。
2. 感知周围其他飞机。
3. 获取自身飞行任务和目标信息。
4. 根据观察生成飞行动作。
5. 将动作交由仿真环境执行。
6. 根据新的环境状态获得奖励和任务反馈。

Agent 不直接修改 BlueSky 的底层物理状态，而是通过标准化动作接口提交控制决策。

## 3.2 Distributed Decision Making

平台的基础建模方式应当是分布式决策。

每个 Agent 根据自身观察独立产生动作。

不同 Agent 之间共享同一个仿真环境，但不要求共享完整的全局信息。

平台应支持两种训练信息组织方式：

- Decentralized Execution：Agent 在执行决策时使用自身局部观察。
- Centralized Training：训练阶段可以通过全局状态支持集中式 Critic。

该设计用于支持 CTDE（Centralized Training with Decentralized Execution）范式。

## 3.3 Parallel Interaction

平台采用 PettingZoo Parallel API 作为第一版核心交互模式。

所有活动 Agent 在同一个决策时刻提交动作。

仿真环境统一收集动作、执行控制指令、推进 BlueSky 仿真时间，再向所有 Agent 返回新一轮观察。

不得因为 Agent 的处理顺序不同而造成不同 Agent 处于不同的仿真时刻。

# 4. 系统功能需求（Functional Requirements）

本节定义整个系统必须实现的功能。

优先级说明：

- **P0：** 第一篇论文必须实现。
- **P1：** 对平台完整性和论文质量有较大帮助，应尽量实现。
- **P2：** 适合后续版本扩展，不作为第一篇论文的必要交付。

## 4.1 仿真引擎集成（Simulation Engine Integration）

系统必须能够将 BlueSky 作为底层仿真引擎使用。

| ID     | 需求                                        | 优先级 |
| ------ | ------------------------------------------- | ------ |
| FR-001 | 初始化 BlueSky 仿真实例。                   | P0     |
| FR-002 | 支持加载和初始化航空交通场景。              | P0     |
| FR-003 | 获取仿真中所有活动飞机的飞行状态。          | P0     |
| FR-004 | 能够向指定飞机下发飞行控制指令。            | P0     |
| FR-005 | 能够控制 BlueSky 仿真时间的推进和暂停。     | P0     |
| FR-006 | 支持仿真环境重置，并能够恢复指定初始条件。  | P0     |
| FR-007 | 支持不同仿真实例之间的状态隔离。            | P0     |
| FR-008 | 支持记录仿真过程中的事件和状态变化。        | P1     |
| FR-009 | 支持对 BlueSky 不同版本的适配和兼容性管理。 | P1     |

系统必须保证多智能体环境能够稳定地访问 BlueSky 的仿真能力，而不要求上层 MARL 算法直接操作 BlueSky 内部对象。

## 4.2 多智能体管理（Agent Management）

系统必须将活动飞机管理为独立的 Agent。

| ID     | 需求                                                  | 优先级 |
| ------ | ----------------------------------------------------- | ------ |
| FR-010 | 为每架飞机分配唯一、稳定的 Agent ID。                 | P0     |
| FR-011 | 建立 Aircraft ID 与 Agent ID 之间的映射。             | P0     |
| FR-012 | 支持 Agent 的初始化和激活。                           | P0     |
| FR-013 | 支持飞机进入仿真空域时动态激活对应 Agent。            | P0     |
| FR-014 | 支持飞机完成飞行任务或离开空域时终止对应 Agent。      | P0     |
| FR-015 | 支持飞机异常终止，并记录对应终止原因。                | P0     |
| FR-016 | 正确区分活动 Agent、已终止 Agent 和尚未激活的 Agent。 | P0     |
| FR-017 | 支持维护当前活动 Agent 的完整列表。                   | P0     |
| FR-018 | 支持记录每个 Agent 的生命周期和飞行历史。             | P1     |

需要明确区分：

- `possible_agents`：环境生命周期中可能存在的 Agent 集合。
- `agents`：当前仍然活动的 Agent 集合。

由于 PettingZoo 的接口要求，第一版应预先定义一个固定的 Agent 标识池，并在场景初始化时为航班分配稳定标识。具体航班可以在 Episode 运行期间动态激活和终止，但不得随意改变环境已经定义的 Agent 空间结构。

系统应能正确处理不同飞机在同一个 Episode 中具有不同的进入时间和离开时间。

## 4.3 同步仿真与动作执行（Synchronized Multi-Agent Simulation）

这是整个系统最重要的核心功能之一。

| ID     | 需求                                                   | 优先级 |
| ------ | ------------------------------------------------------ | ------ |
| FR-019 | 同时接收所有活动 Agent 的动作。                        | P0     |
| FR-020 | 在执行前检查动作的完整性和合法性。                     | P0     |
| FR-021 | 将各 Agent 的动作转换为 BlueSky 支持的飞行控制指令。   | P0     |
| FR-022 | 保证同一决策周期内各 Agent 基于同一仿真状态进行决策。  | P0     |
| FR-023 | 支持统一推进 BlueSky 仿真时间。                        | P0     |
| FR-024 | 支持配置仿真时间步长。                                 | P0     |
| FR-025 | 支持配置 Agent 决策间隔。                              | P0     |
| FR-026 | 保证仿真步长和决策间隔之间具有明确、可验证的时间关系。 | P0     |
| FR-027 | 在每个决策周期后统一生成所有活动 Agent 的新观察。      | P0     |
| FR-028 | 处理在单个决策间隔内发生的飞机生成、终止和异常事件。   | P0     |
| FR-029 | 支持记录每次动作的提交时间、执行时间和对应仿真时间。   | P1     |

系统必须区分：

- Simulation Timestep：BlueSky 内部推进物理仿真的时间步长。
- Decision Interval：Agent 两次决策之间的时间间隔。

例如，BlueSky 可以以较小时间步长持续推进物理仿真，而 Agent 每隔一定时间统一决策一次。

在两个决策时刻之间，Agent 不应被重复要求提供动作，环境应按照既定的飞行控制指令和自动驾驶机制持续推进仿真。

如果飞机在两个决策时刻之间进入空域，应按照预先定义的默认飞行计划或控制策略处理，待下一个决策边界再激活其 Agent 决策。

## 4.4 观察空间（Observation Space）

每个 Agent 必须能够获得描述自身和周围交通情况的局部观察。

| ID     | 需求                                          | 优先级 |
| ------ | --------------------------------------------- | ------ |
| FR-030 | 获取自身位置、速度、航向和高度。              | P0     |
| FR-031 | 获取自身飞行计划和目标信息。                  | P0     |
| FR-032 | 感知周围其他活动飞机。                        | P0     |
| FR-033 | 获取邻近飞机的相对位置、相对速度和高度差。    | P0     |
| FR-034 | 支持计算或获取 CPA、TCPA 等冲突相关信息。     | P0     |
| FR-035 | 支持固定维度的 Observation Space。            | P0     |
| FR-036 | 在邻近飞机数量不足时支持 Padding 和 Masking。 | P0     |
| FR-037 | 提供统一的单位、坐标系和归一化规则。          | P0     |
| FR-038 | 支持配置局部观察范围及邻近飞机数量。          | P1     |
| FR-039 | 支持加入气象、禁飞区等额外环境信息。          | P2     |

首个版本建议采用：

**Own Aircraft State + K Nearest Aircraft + Neighbor Mask + Flight Intent**

其中：

- Own Aircraft State：自身飞机状态。
- K Nearest Aircraft：距离或冲突风险排名靠前的 K 架飞机。
- Neighbor Mask：表示填充位置是否对应真实飞机。
- Flight Intent：航路、目标航点等任务信息。

应使用固定大小的观察结构，避免飞机数量动态变化导致 Observation Space 的维度改变。

此外，系统应提供全局状态接口，用于支持集中式训练。

全局状态不得默认暴露给使用局部观察的分布式执行策略。

## 4.5 动作空间（Action Space）

系统必须允许 Agent 通过离散或连续的飞行控制动作影响 BlueSky 中对应飞机的飞行行为。

| ID     | 需求                                             | 优先级 |
| ------ | ------------------------------------------------ | ------ |
| FR-040 | 提供标准化的动作空间定义。                       | P0     |
| FR-041 | 支持第一版离散飞行控制动作。                     | P0     |
| FR-042 | 支持将 Agent 动作转换为实际的 BlueSky 控制指令。 | P0     |
| FR-043 | 保证动作执行符合相应飞行性能约束。               | P0     |
| FR-044 | 对非法、越界或不可执行的动作进行检查和处理。     | P0     |
| FR-045 | 记录原始动作、实际执行动作和动作修正情况。       | P1     |
| FR-046 | 支持后续增加连续动作空间。                       | P1     |

第一版建议采用可配置的 `MultiDiscrete` 动作空间，包含三个相互独立的控制维度：

1. Heading：航向调整，例如大幅左转、小幅左转、保持、大幅右转、小幅右转。
2. Speed：速度调整，例如减速、保持、加速。
3. Vertical Control：垂直方向控制，例如下降、保持、爬升。

三个控制维度可以组合形成不同的飞行机动。

动作不是对飞机物理位置进行直接修改，而是转换为目标航向、目标速度和目标垂直运动指令，再由 BlueSky 负责执行相应的飞行动力学模拟。

动作的具体数值范围应由配置文件管理，并遵循合理的飞行性能限制。

## 4.6 奖励机制（Reward System）

系统必须提供可配置的奖励计算机制。

| ID     | 需求                           | 优先级 |
| ------ | ------------------------------ | ------ |
| FR-047 | 支持安全性奖励。               | P0     |
| FR-048 | 支持飞行效率奖励。             | P0     |
| FR-049 | 支持任务完成奖励。             | P0     |
| FR-050 | 支持航迹偏离和额外机动成本。   | P0     |
| FR-051 | 支持 Individual Reward。       | P0     |
| FR-052 | 支持 Shared Reward。           | P1     |
| FR-053 | 支持混合奖励模式。             | P1     |
| FR-054 | 支持单独记录每项奖励的组成。   | P0     |
| FR-055 | 支持通过配置文件调整奖励权重。 | P0     |

奖励函数应至少包含以下组成部分：

- Safety：飞行安全和冲突规避。
- Efficiency：飞行时间和飞行路径效率。
- Progress：目标航点和飞行任务完成进度。
- Maneuver Cost：不必要的频繁机动和航迹偏离成本。

奖励体系应具有明确的物理和业务含义。

平台必须允许研究人员了解每个 Agent 获得奖励的具体原因，而不是只返回一个无法解释的累计奖励值。

## 4.7 终止机制（Termination & Truncation）

| ID     | 需求                                 | 优先级 |
| ------ | ------------------------------------ | ------ |
| FR-056 | 支持单个 Agent 独立终止。            | P0     |
| FR-057 | 支持 Episode 整体终止。              | P0     |
| FR-058 | 能够识别飞行任务成功完成。           | P0     |
| FR-059 | 能够识别飞机发生碰撞或严重安全事件。 | P0     |
| FR-060 | 能够识别飞机正常离开任务空域。       | P0     |
| FR-061 | 支持最大仿真时间限制。               | P0     |
| FR-062 | 正确区分 Termination 和 Truncation。 | P0     |
| FR-063 | 为终止事件提供明确原因。             | P1     |

系统应明确区分任务终止和时间截断。

例如：

- 飞机完成飞行任务：对应 Agent 正常终止。
- 飞机离开指定模拟空域：根据场景任务定义终止。
- 飞机发生严重事故：对应 Agent 终止，并记录安全事件。
- Episode 达到最大时间限制：通过 Truncation 表示时间截断。

当环境中的所有 Agent 均已终止，或者 Episode 达到预设终止条件时，环境应正确结束。

## 4.8 场景管理（Scenario Management）

系统必须提供标准化的 ATM 多智能体仿真场景。

| ID     | 需求                             | 优先级 |
| ------ | -------------------------------- | ------ |
| FR-064 | 支持加载预定义仿真场景。         | P0     |
| FR-065 | 支持配置飞机数量和初始状态。     | P0     |
| FR-066 | 支持配置飞机的航路和飞行计划。   | P0     |
| FR-067 | 支持配置飞机进入仿真空域的时间。 | P0     |
| FR-068 | 支持配置交通密度。               | P0     |
| FR-069 | 支持随机生成仿真场景。           | P1     |
| FR-070 | 支持通过随机种子复现同一场景。   | P0     |
| FR-071 | 支持将场景保存为标准化配置文件。 | P0     |
| FR-072 | 支持场景难度分级。               | P1     |
| FR-073 | 支持后续加入复杂空域约束。       | P2     |

第一篇论文至少需要提供三个具有代表性的基础场景：

### Scenario 01：Crossing Conflict

多架飞机沿不同航路飞行，在交叉区域可能产生冲突。

研究目标：验证多智能体基本避碰能力和分布式协同决策能力。

### Scenario 02：Traffic Merging

多架飞机从不同方向汇入同一航路或目标区域。

研究目标：验证飞机间的协调能力、飞行间隔管理及交通流效率。

### Scenario 03：Dense Airspace

在相对有限的空域内，存在较多飞机，并且飞机可以动态进入和离开。

研究目标：验证系统在动态交通和高密度多智能体环境中的正确性、运行性能和可扩展性。

每种场景应支持不同飞机数量、交通密度、初始位置、航路和随机种子。

## 4.9 MARL 算法集成（MARL Integration）

平台应当允许研究人员直接将 PettingZoo 环境接入主流 MARL 算法实现。

| ID     | 需求                                     | 优先级 |
| ------ | ---------------------------------------- | ------ |
| FR-074 | 提供标准 PettingZoo Parallel API。       | P0     |
| FR-075 | 通过 PettingZoo 官方 Parallel API 测试。 | P0     |
| FR-076 | 支持独立于环境核心的策略实现。           | P0     |
| FR-077 | 能够接入 IPPO。                          | P0     |
| FR-078 | 能够接入 MAPPO。                         | P0     |
| FR-079 | 支持训练参数配置。                       | P0     |
| FR-080 | 支持模型保存和加载。                     | P0     |
| FR-081 | 支持训练过程中的指标记录。               | P0     |
| FR-082 | 支持独立的模型评估流程。                 | P0     |
| FR-083 | 支持未来接入其他 MARL 算法。             | P1     |

平台不能依赖某一种强化学习算法才能运行。

环境核心、策略网络和训练框架之间应当保持独立。

第一篇论文不要求提出新的 MARL 算法。IPPO 和 MAPPO 主要用于验证平台能够支持标准多智能体强化学习任务。

## 4.10 评价与实验管理（Evaluation & Experiment Management）

系统必须提供统一的实验数据记录和性能评价能力。

| ID     | 需求                                    | 优先级 |
| ------ | --------------------------------------- | ------ |
| FR-084 | 记录每个 Episode 的运行结果。           | P0     |
| FR-085 | 记录 Agent 的完整飞行轨迹。             | P0     |
| FR-086 | 记录安全事件和冲突事件。                | P0     |
| FR-087 | 记录任务完成情况。                      | P0     |
| FR-088 | 记录飞行时间和航迹效率。                | P0     |
| FR-089 | 记录仿真吞吐量和运行时间。              | P0     |
| FR-090 | 支持按场景和算法汇总结果。              | P0     |
| FR-091 | 支持导出 CSV、JSON 等常用实验数据格式。 | P0     |
| FR-092 | 支持实验配置、随机种子及代码版本关联。  | P0     |
| FR-093 | 支持多次独立实验的统计分析。            | P0     |
| FR-094 | 支持实验结果的可视化。                  | P1     |

系统应至少提供以下评价指标：

**安全性指标：**

- Collision Count：碰撞次数。
- Loss of Separation：失去规定安全间隔的事件数量。
- Conflict Rate：冲突发生率。
- Minimum Separation：最小飞机间隔。

**运行效率指标：**

- Average Flight Time：平均飞行时间。
- Average Path Length：平均飞行路径长度。
- Delay：相对于基准计划的延误。
- Task Completion Rate：任务完成率。
- Throughput：单位时间内完成任务的飞机数量。

**控制质量指标：**

- Heading Deviation：航向偏离程度。
- Number of Maneuvers：机动次数。
- Control Smoothness：控制平滑程度。

**算法性能指标：**

- Episode Return：累计奖励。
- Training Convergence：收敛表现。
- Sample Efficiency：样本效率。
- Performance Variance：不同随机种子下的表现差异。

**仿真系统指标：**

- Simulation Steps per Second。
- Wall-clock Time per Episode。
- Environment Step Latency。
- Memory Consumption。
- CPU Utilization。
- Agent Scalability。

安全性评价必须基于明确的安全间隔规则和事件判定标准。不能仅依靠奖励函数中的安全奖励判断系统是否安全。

# 5. 非功能需求（Non-Functional Requirements）

非功能需求决定该平台能否成为可靠的科研基础设施。

## 5.1 正确性（Correctness）

| ID      | 需求                                                       | 优先级 |
| ------- | ---------------------------------------------------------- | ------ |
| NFR-001 | 必须符合 PettingZoo Parallel API 规范。                    | P0     |
| NFR-002 | 多个 Agent 必须基于同一决策时刻的环境状态决策。            | P0     |
| NFR-003 | 动作执行不得绕过 BlueSky 正常的飞行动力学更新机制。        | P0     |
| NFR-004 | Agent 生命周期变化必须符合预定规则。                       | P0     |
| NFR-005 | Observation、Action、Reward 和终止信息必须具有一致的语义。 | P0     |
| NFR-006 | 所有关键状态必须使用明确的单位和坐标系。                   | P0     |

## 5.2 仿真一致性（Simulation Fidelity）

系统必须尽可能保持 BlueSky 原有的仿真行为。

在不引入智能体干预的条件下，通过直接运行 BlueSky 和通过 BlueSky-PettingZoo 运行相同场景进行对照。

比较：

- 飞机位置。
- 飞行速度。
- 飞行高度。
- 飞机航向。
- 仿真事件。
- 飞行轨迹。

对照实验应使用相同的初始条件、仿真参数和控制指令，并明确数值误差容许范围。

不能因为增加 PettingZoo 接口而无意修改底层仿真的飞行行为。

## 5.3 可复现性（Reproducibility）

| ID      | 需求                          | 优先级 |
| ------- | ----------------------------- | ------ |
| NFR-007 | 支持固定随机种子。            | P0     |
| NFR-008 | 支持完整记录实验配置。        | P0     |
| NFR-009 | 支持记录 BlueSky 和平台版本。 | P0     |
| NFR-010 | 支持重复运行相同场景。        | P0     |
| NFR-011 | 支持记录训练算法和模型参数。  | P0     |
| NFR-012 | 支持导出完整实验结果。        | P0     |

相同的环境配置和随机种子应尽可能产生一致的初始场景和仿真结果。

对于涉及并行计算或非确定性执行的部分，应明确记录其随机源和复现限制。

## 5.4 可扩展性（Scalability）

系统应支持逐步增加参与仿真的飞机数量。

应能够测量不同 Agent 数量下的运行性能，判断系统是否能够支持高密度空中交通仿真。

系统应当在设计上支持后续增加新的观察变量、动作类型、奖励组件和仿真任务，而不需要大规模重构环境核心。

## 5.5 可扩展与可维护性（Extensibility & Maintainability）

- 仿真引擎适配、Agent 管理、观察构造、动作执行、奖励计算和场景管理应具有明确职责。
- 不同奖励函数不应依赖修改核心 Agent 管理代码。
- 新增场景不应要求重新实现整个环境接口。
- 新增 MARL 算法不应要求修改 BlueSky 适配层。
- 平台应提供明确、稳定的公共接口。
- 应提供完整的安装说明、使用示例和 API 文档。

## 5.6 运行隔离与稳定性（Isolation & Reliability）

- 不同仿真实例之间不得发生状态污染。
- 并行运行多个环境时，应能够隔离仿真时钟、飞机状态和场景数据。
- 仿真异常应能被检测并报告。
- 不允许静默忽略关键仿真错误。
- 应支持长时间运行的训练任务。
- 应正确释放仿真资源。

## 5.7 易用性（Usability）

其他研究人员应能按照文档完成以下工作：

1. 安装平台。
2. 创建仿真环境。
3. 加载一个预定义场景。
4. 创建并运行多个 Agent。
5. 执行一个 Parallel API 交互周期。
6. 接入一个 MARL 算法。
7. 运行基准实验。
8. 导出和分析实验结果。

平台应提供简洁、直观的 Python API。

# 6. 第一篇论文必须支持的基准实验（Research Experiments）

本项目最终需要通过实验验证平台的有效性。

实验不能仅仅证明代码能够正常运行，还必须证明平台具有科研价值。

## E1：API Compliance & Functional Validation

**目的：** 验证平台是否正确实现 PettingZoo 多智能体环境接口。

验证内容：

- 官方 Parallel API 测试通过。
- Observation 和 Action Space 合法。
- 多智能体动作可以正确提交。
- 多智能体奖励能够正确返回。
- Agent 动态加入和终止行为符合设计。
- Episode 能够正确重置和结束。

预期成果：接口验证报告和自动化测试结果。

## E2：Simulation Fidelity Validation

**目的：** 验证平台是否保持 BlueSky 原有的仿真能力。

实验方法：

使用相同场景和相同飞行控制指令，分别运行原始 BlueSky 和 BlueSky-PettingZoo。

比较两种执行方式下飞机的飞行状态和轨迹。

预期成果：

- 轨迹对照数据。
- 状态误差统计。
- 仿真行为一致性分析。

## E3：Performance & Scalability Evaluation

**目的：** 测量平台在不同飞机数量下的运行效率和资源消耗。

实验设置：

根据硬件能力逐步增加飞机数量，例如 5、10、20、50、100 架。

测量：

- Simulation Steps per Second。
- Wall-clock Time。
- Environment Step Latency。
- CPU Utilization。
- Memory Consumption。

预期成果：不同 Agent 规模下的性能曲线及扩展性分析。

不预设未经测试的性能结论，实际结果必须基于实验测量。

## E4：Multi-Agent Reinforcement Learning Benchmark

**目的：** 验证平台能否实际支持 MARL 算法训练和评估。

至少接入：

- Rule-based Controller：传统规则控制基线。
- IPPO：独立策略优化基线。
- MAPPO：集中训练、分布式执行基线。

在相同的场景、交通条件和评价标准下比较各方法的表现。

评价内容：

- 安全性。
- 任务完成率。
- 飞行效率。
- 训练收敛情况。
- 不同随机种子下的稳定性。

预期成果：算法比较实验和基准结果表。

## E5：Ablation & Configuration Study

**目的：** 分析不同仿真建模与环境参数对算法表现的影响。

建议研究：

- 不同局部观察范围。
- 不同邻近飞机数量 K。
- 不同决策间隔。
- Individual Reward 与 Shared Reward。
- 不同交通密度。

预期成果：不同配置对安全性、效率及学习表现的影响分析。

# 7. 系统边界（Scope & Out of Scope）

为了保证第一篇论文能够完成，必须限制第一版的研究范围。

## 7.1 第一篇论文必须实现的内容（In Scope）

1. BlueSky 底层仿真引擎集成。
2. Aircraft-centric Agent 建模。
3. Agent 动态生命周期管理。
4. 多智能体同步决策和执行。
5. PettingZoo Parallel API。
6. 固定维度的局部观察。
7. 标准化飞行动作空间。
8. 可配置奖励机制。
9. 基础 ATM 多智能体场景。
10. IPPO 和 MAPPO 算法接入。
11. 仿真正确性验证。
12. 性能与可扩展性评估。
13. 实验记录和可复现性支持。
14. 完整的文档和开源使用示例。

## 7.2 第一篇论文暂不要求实现的内容（Out of Scope）

以下内容可以作为未来研究方向，但不能成为第一篇论文的必要前置条件：

- Sector-centric Agent。
- 多层级 Hierarchical MARL。
- LLM-based Agent。
- LLM 与 MARL 混合决策架构。
- Dynamic Airspace Configuration。
- 多扇区协同控制。
- 复杂天气和突发事件管理。
- 完整 UAM / eVTOL 交通仿真。
- 面向真实空管系统的部署。
- 全新的强化学习算法设计。
- 大规模分布式训练集群。

这些能力可以通过平台预留扩展接口，但不应延误第一版核心能力的完成。

# 8. 项目最终交付物（Deliverables）

项目完成时，应交付以下成果。

## D1：开源仿真平台

BlueSky-PettingZoo 完整源代码。

应包括：

- BlueSky Adapter。
- Multi-Agent Environment Core。
- PettingZoo Parallel Environment。
- Agent Manager。
- Observation Builder。
- Action Dispatcher。
- Reward System。
- Termination Manager。
- Scenario Manager。
- Evaluation Module。

## D2：Benchmark Suite

至少包含三类标准 ATM 仿真场景：

- Crossing Conflict。
- Traffic Merging。
- Dense Airspace。

每种场景应提供配置文件、初始化条件和使用说明。

## D3：MARL Baseline Implementations

提供能够实际训练和评估的：

- Rule-based Controller。
- IPPO。
- MAPPO。

并提供训练配置及模型评估流程。

## D4：实验数据与可视化

包括：

- 飞机轨迹。
- 冲突事件记录。
- 训练曲线。
- 安全性评价。
- 飞行效率评价。
- 系统性能数据。
- 多次随机实验的统计结果。

## D5：技术文档

包括：

- 项目安装文档。
- Quick Start。
- API Reference。
- Environment Configuration。
- Scenario Documentation。
- MARL Integration Guide。
- Benchmark Guide。
- Reproducibility Guide。

## D6：学术论文

完成一篇以多智能体仿真框架设计、实现和实验验证为主要内容的论文。

论文应详细说明：

- 研究动机和现有问题。
- 系统设计和技术实现。
- Agent 抽象和交互机制。
- 仿真场景与基准任务。
- 仿真一致性验证。
- 系统性能和可扩展性。
- MARL 算法基准实验。
- 平台局限性和未来扩展方向。

# 9. 项目验收标准（Acceptance Criteria）

项目不能仅以代码完成或环境能够运行作为最终验收标准。

必须满足以下条件：

| 验收项                 | 验收标准                                 |
| ---------------------- | ---------------------------------------- |
| BlueSky Integration    | 能够正确初始化、重置、推进和访问仿真状态 |
| Aircraft-Agent Mapping | 每架活动飞机均具有稳定的 Agent 身份      |
| Dynamic Lifecycle      | 飞机动态加入和离开时，Agent 生命周期正确 |
| Parallel Interaction   | 多个 Agent 能够在统一时间下同步决策      |
| Observation            | 所有观察均符合预定空间结构和数值约束     |
| Action                 | 动作能够正确转换为合法飞行控制指令       |
| Reward                 | 奖励组成清晰、可配置、可追踪             |
| Termination            | 正确处理单 Agent 和整个 Episode 的终止   |
| PettingZoo Compliance  | 官方 Parallel API 测试通过               |
| Scenario Suite         | 三种基础场景能够独立加载和运行           |
| MARL Integration       | IPPO 和 MAPPO 能够完成训练与评估流程     |
| Simulation Fidelity    | 完成与原始 BlueSky 的对照实验            |
| Scalability            | 完成不同飞机数量下的性能测试             |
| Reproducibility        | 能够记录实验配置并复现初始场景           |
| Documentation          | 其他研究人员能够按照文档独立运行示例     |

所有关键验收项均应具备自动化测试、实验数据或可检查的文档证据。

# 10. 项目成功的最终定义（Definition of Success）

只有同时满足以下三个层面的目标，才能认为整个项目完成。

**第一层：软件工程成果**

构建一个结构清晰、接口标准化、能够稳定运行的 BlueSky-PettingZoo 多智能体仿真平台。

**第二层：科研实验成果**

通过仿真一致性、性能、可扩展性以及 MARL 基准实验，证明平台可以可靠地支持飞机中心化多智能体空中交通管理研究。

**第三层：学术成果**

形成一篇具有清晰研究问题、明确技术贡献、完整实验验证和可复现结果的仿真平台论文，并公开项目源代码和实验材料。

本项目最终应成为一个可供其他研究人员使用的 ATM 多智能体仿真基础设施，而不是仅供作者个人运行某一个强化学习算法的实验代码。

# 11. 项目核心定位

**BlueSky-PettingZoo 的核心价值不是实现某一种避碰算法，而是为飞机中心化的多智能体空中交通管理研究提供一个标准化、可扩展、可复现的仿真环境。**

平台以 BlueSky 提供真实的航空交通仿真能力，以 PettingZoo 提供标准化的多智能体交互接口，以 Benchmark Suite 提供可比较的研究任务，以实验评估体系提供可验证的科研证据。

最终实现从仿真环境、智能体建模、场景定义、算法接入到实验评估的完整研究闭环。
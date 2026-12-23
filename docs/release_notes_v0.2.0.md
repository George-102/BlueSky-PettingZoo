# BlueSky-PettingZoo v0.2.0

第二个公开版本：在 v0.1.0 飞机中心化 ATM 仿真平台之上，补齐真实 BlueSky 引擎上的完整科研实验、统计与论文数字闭环，并提供 CPU-only 一键复现入口。v0.1.0 的 tag、结果与 Zenodo 归档（DOI `10.5281/zenodo.25473685`）保持不变。

## 亮点

- **真实引擎完整基准（Tier B，36/36 done）**：协议 `e4_real.yaml`（sha256 `335ab982…`），IPPO 完成率 0.842 / 0.683 / 0.940，MAPPO 0.533 / 0.358 / 0.510，Rule 在 crossing 达 1.000；全部零碰撞。两级聚合 + 按训练种子配对 bootstrap CI + Wilcoxon/Holm + Cliff's δ，无统计显著性时如实报告效应方向与功效限制（n=3）。
- **泛化与迁移（E7 / E8）**：密度、决策间隔、未见评估种子与几何扰动四维泛化；E8-a/b 运动学保真度与 E8-c sim-to-real 策略迁移落差及可迁移/不可迁移结论。
- **正式预算双维消融（exp-012）**：奖励共享 λ∈{0, 0.5, 1} 与决策间隔 dt∈{1, 5, 10} s 独立扫描，真实引擎与 FakeEngine 同预算同种子对照（144 个非参考点 run，360 行 CSV）。真实引擎 λ=0/0.5/1 平均完成率 0.644/0.437/0.167，推翻 E5 短预算“λ 平坦”假象；dt=1/5/10 s 为 0.159/0.644/0.634。详见论文 E5.2 与 `docs/experiment_log.md` §19。
- **论文与数字门禁**：cas-dc LaTeX 论文 17 页、`missing_chars=0`；987 个纯字母 `\Bpz...` 数字宏与 540 处正文引用由 `results/tables` 自动重算并精确校验；修复 xeLaTeX 数学负号渲染为 `*` 的 ToUnicode 映射问题，并加入 `pdftotext` 自动门禁。
- **完美复现能力**：`mise run reproduce` 一键执行 `init` → `exp:smoke` → `exp:report` → `stats:verify` → `paper:repro:check` → 确定性指标逐项比对；16 项确定性指标容差全部 0.0，`wall_time_s`/`env` 显式排除并写入 `results/repro_report.json`。论文附录 C 与 `docs/reproducibility.md` §6.2 由同一脚本生成 12 个协议完整 64 位 SHA-256、15 条命令、种子与环境清单，PDF 文本中哈希逐字可提取。
- **CPU-only 与可部署性**：`uv.lock` 固定 CPU-only torch，无 CUDA 依赖；全部验证在 Intel Core Ultra 5 125H（14 物理核、无 GPU）上完成。

## 验证

```bash
mise run init                 # 依赖同步 + ruff + mypy + unit/api 测试
mise run verify               # ruff + mypy（71 源文件）+ unit/api 全部通过
mise run reproduce            # 冒烟 + 报表/论文一致性 + 确定性逐项比对
mise run paper:build          # 17 页 PDF，missing_chars=0，PDF 哈希可提取
mise run exp:exp012:report    # exp-012 报告与图表完整性校验
uv run pytest tests -q        # 含真实 BlueSky 集成测试
```

最终提交 `b683976` 的独立干净 `git clone` 实测：`mise run reproduce && mise run paper:build` 退出码 0，16 项确定性指标与 Windows Python 3.12.16 归档基线逐项 0.0 差异，重建 PDF 文本与仓库版本逐字一致。

## 快速开始

```bash
mise run init
mise run exp:smoke
mise run reproduce
mise run paper:build
```

## 已知边界

- 本地 Tier B `checkpoint.pt` 仅存 2/36（结果 JSON 完整）；跨机器/线程 PPO 训练因 BLAS/OMP 浮点归约非逐位一致，引擎状态与动作重放逐位一致（容差 0.0）。
- Tier B 与 exp-012 均为 3 个独立训练种子，非参数检验功效有限；E7 为单训练种子描述性结果。
- 无 GPU/CUDA，未做 GPU 吞吐对比；E3 复测结果 `e3_perf_real.json` 溯源见 `docs/reproducibility.md` §7。
- 本版本的 Zenodo v0.2.0 归档与 DOI 回填需 `ZENODO_TOKEN`：`ZENODO_TOKEN=... mise run release:zenodo`。

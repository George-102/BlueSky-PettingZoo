# Windows + CUDA + RTX 5060 部署手册（docs-004）

目标：新机器按本手册完成工具链安装、CUDA 版 torch 验证与首次训练。适用于 Windows 11 + NVIDIA RTX 5060（CUDA 12.x），CPU-only 机器亦可按“CPU 路径”完成全部步骤（跳过 CUDA 段）。

## 1. 前置条件

- Windows 11 64 位；RTX 5060 驱动已安装（`nvidia-smi` 可运行，Driver ≥ 550）。
- 磁盘：依赖约 3 GB，BlueSky 导航数据缓存约 100 MB。
- 网络：首次 `uv sync` 需访问 PyPI；CUDA 版 torch 需访问 PyTorch 官方源。

## 2. 工具链安装

```powershell
# 1) mise（命令入口，仓库唯一入口）
winget install jdx.mise
# 或：scoop install mise

# 2) uv（依赖解析与锁定）
winget install astral-sh.uv
# 校验
mise --version
uv --version
```

进入仓库根目录后：

```powershell
cd C:\Users\<你>\Code\Bluesky-PettingZoo
mise run init        # = uv sync --extra dev --extra train --extra plot + ruff/mypy/pytest
```

`mise run init` 成功即表示 CPU 路径完全可用。`uv.lock` 锁定 `bluesky-simulator==1.1.1` 等版本，不要手动改 `pyproject.toml` 的依赖版本。

## 3. CUDA 版 torch 安装与验证

CPU 路径安装的 torch 是 `2.16.0+cpu`。要在 RTX 5060 上跑 PPO 更新前向，需替换为 CUDA 版：

```powershell
# 按 CUDA 12.4 轮子安装（RTX 5060 / Driver ≥ 550 支持）
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu124
# 校验 uv.lock 不被破坏：安装后重新同步会还原 CPU 版，正式训练前不要再跑 uv sync --extra train
```

验证命令与期望输出：

```powershell
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
```

期望（CUDA 机器）：`2.x.x+cu124 12.4 True NVIDIA RTX 5060`。
CPU-only 机器：`2.16.0+cpu None False NO GPU`——这是正常降级，`--device cuda` 会在启动前明确报错（见 §5）。

**性能预期**：网络为 `[64,64]` MLP，PPO 更新在总墙钟中占比 < 1%（见 `docs/perf_baseline.md` 训练更新耗时节），GPU 对正式基准几乎无加速。默认仍用 `--device cpu`；CUDA 仅用于可复现性核验（`scripts/check_eval_consistency.py --devices cpu,cuda`）。

## 4. 首次训练与产物清单

### 4.1 冒烟（fake 引擎，分钟级，不依赖 GPU）

```powershell
mise run exp:smoke
```

期望输出：`[smoke] 6/6 ... 汇总与 run_meta 校验通过` + `SMOKE_OK`。产物写入 `results/smoke/`（已忽略，不污染正式结果）。

### 4.2 首次真实引擎 run（正式链路）

```powershell
uv run python experiments/run_protocol.py experiments/protocols/tier_a.yaml --workers 2 --memory-sample-every 1 --log-max-bytes 65536 --max-steps 9000 --max-wall-seconds 14400
```

- tier_a.yaml：`engine: bluesky`、`formal: true`、crossing 4 架 × {ippo, mappo} × 2 种子 × 5 评估种子，8192 步。
- 本机实测约 12 分钟完成 4 个 run（见 `docs/experiment_log.md` §12）。
- 产物：`results/tier_a.json`（汇总）、`results/tier_a_run_meta.json`（协议哈希 + 硬件指纹）、`results/runs/tier_a/<场景>/<方法>/seed<k>/` 下 6 个标准文件（config.json / progress.json / checkpoint.pt / train_history.json / eval.json / run.log）加 `resource.json`（内存采样）。

### 4.3 资源守护（长跑可选）

`run_protocol.py` 提供 5 个守护参数，默认 0=关闭，正式长跑建议开启：

| 参数 | 含义 | 建议值 |
| --- | --- | --- |
| `--max-steps N` | 单 run 步数上限，超过即熔断 | 协议预算 + 10% |
| `--max-wall-seconds S` | 单 run 墙钟超时 | 单 run 预期 × 2 |
| `--memory-sample-every K` | 每 K 个 rollout 采样 RSS 到 resource.json | 1 |
| `--log-max-bytes B` | run.log 超过阈值轮转 | 65536 |
| `--log-backups N` | 日志轮转保留份数 | 2 |

熔断后 run 标记 `failed`、写 `guard.json` 与 `resource.json`，保留 checkpoint/history/run.log，可用 `--resume` 续跑；`--max-retries 2` 控制重试上限。

## 5. `--device cpu` 与 `--device cuda` 验证

```powershell
# CPU（默认，任何机器可用）
uv run python experiments/run_protocol.py experiments/protocols/tier_a.yaml --device cpu --max-runs 1

# CUDA（仅 CUDA 机器）
uv run python experiments/run_protocol.py experiments/protocols/tier_a.yaml --device cuda --max-runs 1
```

期望输出均含末行 `crossing ippo seed=0 ret=... comp=... wall=...s device=cpu|cuda`。CUDA 不可用却请求 `--device cuda` 时，启动前明确报错：

```
RuntimeError: --device cuda 被请求，但 torch 未检测到可用 CUDA 设备（torch=2.16.0+cpu, cuda=None）；请安装 CUDA 版 torch 或改用 --device cpu
```

不会跑到一半才失败。run_meta 的 `config_snapshot.extra.hardware` 记录 `device/cpu_count/torch/cuda/cuda_available/gpu`，可据此核对本次 run 的实际设备。

## 6. 常见故障排查

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `mise run init` 失败 `ModuleNotFoundError: No module named 'torch.nn'` | 依赖没装 train extra | 确认 `mise.toml` 的 install 为 `uv sync --extra dev --extra train --extra plot` |
| `torch.cuda.is_available()=False` | 装了 CPU 版 torch 或驱动过旧 | 按 §3 重装 CUDA 版；`nvidia-smi` 确认驱动；不要在此后重跑 `uv sync` |
| `--device cuda` 报错但 `nvidia-smi` 正常 | PyTorch 与 CUDA 版本不匹配 | 核对 `torch.version.cuda` 与驱动支持版本，换对应 `cuXXX` 索引源 |
| BlueSky 初始化失败 / 导航数据库读取异常 | 首次运行缓存缺失或路径含中文/空格 | 删除 `C:\Users\<你>\bluesky\cache` 让其重建；仓库路径避免中文 |
| `Warning: RTree could not be loaded` | 可选依赖缺失 | 可忽略；仅影响 `areafilter.get_intersecting/get_knearest`，不影响训练 |
| 日志出现 `资源守护熔断: reason=max_steps` | run 步数超过 `--max-steps` | 调大该阈值至协议预算以上，或检查训练是否异常不收敛 |
| `run.log` 出现 `run.1.log` | 日志轮转触发（正常） | 历史日志在 `run.N.log`，最新在 `run.log` |
| 续训报“协议哈希不一致” | 协议文件被改动 | 用原协议文件续训，或确认改动后从头重跑 |
| pytest 退出码 1 但正文全绿 | 工具层 safe-delete 拦截临时目录清理 | 非测试失败；以正文 `passed` 数为准 |

## 7. 一键核验清单

```powershell
mise run init                       # 依赖 + ruff/mypy/pytest
mise run exp:smoke                  # 端到端冒烟
mise run exp:determinism            # 真实引擎确定性
uv run python scripts/bench_update.py --devices cpu,cuda --out results/update_bench.json
```

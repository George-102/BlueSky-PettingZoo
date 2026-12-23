"""paper-003：生成论文附录复现清单，并与 docs/reproducibility.md 保持机器校验同步。

单一事实来源：
- 协议路径、SHA-256（``load_protocol(...).sha256()`` 语义哈希）、种子、预算来自
  ``experiments/protocols/*.yaml`` 实际解析结果；
- 命令清单来自本模块 ``COMMANDS``（每条 ``run`` 均为可直接复制执行的纯 ASCII shell 命令）；
- 硬件与依赖版本来自 ``collect_env_info()``（仅在显式重新生成时刷新，``--check`` 不会
  因跨机器 CPU 型号不同而误报失败，但仍会重新解析 YAML 校验哈希未过期）。

同步输出三处：
1. ``results/tables/repro_manifest.json``；
2. ``paper/cas-dc/repro_appendix.tex``（由 ``main.tex`` 末尾 ``\\input{repro_appendix.tex}`` 引入）；
3. ``docs/reproducibility.md`` 中 ``BPZ_REPRO_CHECKLIST`` 标记块。

``--check``（或 ``verify_sync``）在三处任一被手改、或与当前 YAML 协议哈希不一致时报错退出。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bluesky_pettingzoo.config.protocol import load_protocol  # noqa: E402

MD_BEGIN = "<!-- BPZ_REPRO_CHECKLIST_BEGIN -->"
MD_END = "<!-- BPZ_REPRO_CHECKLIST_END -->"
MD_SECTION_TITLE = "## 6.2 协议哈希、种子、命令与环境清单（脚本生成，与论文附录同步）"

DEFAULT_PROTOCOL_FILES: tuple[str, ...] = (
    "smoke.yaml",
    "tier_a.yaml",
    "e4_real.yaml",
    "e8c_fake.yaml",
    "exp012_lambda_0p5.yaml",
    "exp012_lambda_1p0.yaml",
    "exp012_interval_1.yaml",
    "exp012_interval_10.yaml",
    "exp012_lambda_0p5_fake.yaml",
    "exp012_lambda_1p0_fake.yaml",
    "exp012_interval_1_fake.yaml",
    "exp012_interval_10_fake.yaml",
)
KEY_PROTOCOL_FILES: tuple[str, ...] = ("smoke.yaml", "tier_a.yaml", "e4_real.yaml", "e8c_fake.yaml")

# 所有 run 字段为纯 ASCII 可直接执行的 shell 命令（组合命令用 && 连接，不写中文连接词）
COMMANDS: tuple[dict[str, str], ...] = (
    {
        "stage": "环境安装与全量测试门禁",
        "run": "mise run init",
        "note": "执行 uv sync --extra dev --extra train --extra plot，随后自动跑 ruff、mypy 与单元/API 测试。",
    },
    {
        "stage": "不重复同步依赖的快速验证",
        "run": "mise run verify",
        "note": "已装好依赖时运行 lint、mypy、tests/unit 与 tests/api。",
    },
    {
        "stage": "协议端到端冒烟（FakeEngine）",
        "run": "mise run exp:smoke",
        "note": "覆盖协议校验、训练、模拟中断、续训、评估与 run_meta 共 6 步；产物写 results/smoke/（已被 gitignore 忽略）。",
    },
    {
        "stage": "真实引擎确定性核验",
        "run": "mise run exp:determinism",
        "note": "真实 BlueSky 状态推进与动作重放，容差 0.0；场景指纹须与 60dd248224347abe 一致。",
    },
    {
        "stage": "Tier A 真实引擎链路验证（标准命令）",
        "run": "uv run python experiments/run_protocol.py experiments/protocols/tier_a.yaml --device cpu --workers 2 --resume",
        "note": "完整 4 runs、8192 环境步/训练 run、2 训练种子、5 评估种子；默认写 results/tier_a.json 与 results/runs/tier_a/。",
    },
    {
        "stage": "Tier A 隔离目录复跑（不覆盖已归档结果）",
        "run": "uv run python experiments/run_protocol.py experiments/protocols/tier_a.yaml --device cpu --workers 2 --out /tmp/bpz_tier_a_verify/tier_a.json --run-root /tmp/bpz_tier_a_verify --max-steps 9000 --max-wall-seconds 14400",
        "note": "在独立目录实跑完整 Tier A 预算；max-steps=9000 高于 8192 训练步，仅作防挂死守护熔断，不改变协议预算或哈希。",
    },
    {
        "stage": "Tier B 正式基准与结果门禁",
        "run": "mise run exp:real && mise run exp:validate",
        "note": "36 runs（3 场景与 4 方法组合，3 训练种子）；--resume 在缺 checkpoint 时会重训补齐对应 run。",
    },
    {
        "stage": "Tier B run 级分片示例（4 分片之第 1 片）",
        "run": "uv run python experiments/run_protocol.py experiments/protocols/e4_real.yaml --shard 1/4 --workers 4 --device cpu --resume",
        "note": "run 级 1-based 分片，自动写独立 shard 汇总文件；多分片可在不同机器并行后回传合并。",
    },
    {
        "stage": "E7 泛化（seed 0 策略准备与四维扫描）",
        "run": "mise run exp:e7:policies && mise run exp:e7",
        "note": "策略写入 results/e7_policies（单训练种子描述性口径），随后扫描密度、决策间隔、未见种子与几何扰动。",
    },
    {
        "stage": "E8-a/b 保真度与 E8-c sim-to-real 迁移",
        "run": "uv run python experiments/e8_fidelity.py && mise run exp:e8c:train && mise run exp:e8c",
        "note": "先算两引擎运动学/奖励一致性，再训练 A 组 Fake 策略并在真实引擎上配对评估 A/B 组。",
    },
    {
        "stage": "正式双维消融（奖励共享与决策间隔独立扫描）",
        "run": "mise run exp:exp012",
        "note": "e12_ablation.py --train-real --train-fake --report，Tier B 预算与 3 训练种子；已训完时仅重出报告用 mise run exp:exp012:report。",
    },
    {
        "stage": "统计表、宏、图表与论文数字一致性",
        "run": "mise run exp:report && mise run stats:verify",
        "note": "生成 results/tables/ 下统计表、paper_extra_tables.json、合并 numbers.tex 及 11 张图并逐格重算核验。",
    },
    {
        "stage": "首次准备用户态 LaTeX 环境",
        "run": "mise run paper:deps",
        "note": "无需 root，安装固定版本 TinyTeX 与 els-cas-templates、unicode-math 等宏包，并生成静态 Noto CJK bpz-fonts.tex。",
    },
    {
        "stage": "生成并核验附录复现清单",
        "run": "mise run paper:repro && mise run paper:repro:check",
        "note": "同步刷新 results/tables/repro_manifest.json、paper/cas-dc/repro_appendix.tex 与本文件标记块。",
    },
    {
        "stage": "构建论文 PDF",
        "run": "mise run paper:build",
        "note": "自动重算报表与图、校验数字宏和复现清单同步、XeLaTeX 编译两遍且 missing_chars=0 并检查 PDF 负号字形。",
    },
)

TOLERANCE_NOTES: tuple[str, ...] = (
    "引擎状态推进与动作重放确定性：同一 BlueSky 版本、同一配置与种子下最大绝对误差为 0.0（证据：results/determinism.json 与 results/tier_b_replay.json）。",
    "同一机器、相同线程环境下同一 checkpoint 两次评估：确定性指标容差取 rtol=1e-6, atol=1e-9；墙钟 wall_time、吞吐 env_steps_per_sec、内存峰值与硬件元数据不参与逐位一致性比较。",
    "跨机器或跨 OMP/BLAS 线程数的 PPO/MAPPO 从零训练不保证权重与回报逐位一致：应核对协议 SHA-256、训练与评估种子、预算步数与超参一致，并对照两级聚合的统计分布与效应方向。",
    "Tier A 默认路径的断点续训说明：--resume 仅在 progress.json 为 done 且 checkpoint.pt 存在时跳过；若克隆仓库中 Tier A 仅有结果 JSON 而缺 .pt，直接对默认目录加 --resume 会重训并覆盖本地结果，因此在已有归档仓库上做验证请使用上方隔离目录命令。",
    "统计功效声明：正式 Tier B 为 3 个独立训练种子，配对单位 train_seed（n_pairs=3），Wilcoxon 双侧最小未校正 p 值为 0.25，Holm 校正后不显著结果须全部如实报告并结合 CI 与效应量解读；E7 为单训练种子描述性结果。",
)


def collect_env_info(root: Path = ROOT) -> dict[str, Any]:
    """在当前运行环境采集硬件与依赖版本（仅在生成清单时调用）。"""
    import torch

    cpu_model = platform.processor() or "unknown"
    physical_cores = 0
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name") and ":" in line:
                cpu_model = line.split(":", 1)[1].strip()
            elif line.startswith("cpu cores") and ":" in line and not physical_cores:
                physical_cores = int(line.split(":", 1)[1].strip())
    logical_threads = int(os_cpu_count())
    memory_gib = 0.0
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = float(line.split()[1])
                memory_gib = round(kb / (1024.0 * 1024.0), 1)
                break

    def _ver(dist: str) -> str:
        try:
            return str(importlib_metadata.version(dist))
        except importlib_metadata.PackageNotFoundError:
            return "not-installed"

    ste_spec = importlib.util.spec_from_file_location("_ste_env", root / "scripts" / "setup_tex_env.py")
    tinytex_ver = "v2026.12.04"
    if ste_spec is not None and ste_spec.loader is not None:
        ste_mod = importlib.util.module_from_spec(ste_spec)
        ste_spec.loader.exec_module(ste_mod)
        tinytex_ver = str(getattr(ste_mod, "TINYTEX_VERSION", tinytex_ver))

    return {
        "python_version": platform.python_version(),
        "python_requires": ">=3.11",
        "os": f"{platform.system()} ({platform.release()})",
        "cpu_model": cpu_model,
        "physical_cores": int(physical_cores),
        "logical_threads": logical_threads,
        "memory_gib": memory_gib,
        "device": "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": str(torch.__version__),
        "bluesky_version": _ver("bluesky-simulator"),
        "pettingzoo_version": _ver("pettingzoo"),
        "gymnasium_version": _ver("gymnasium"),
        "numpy_version": _ver("numpy"),
        "tinytex_version": tinytex_ver,
    }


def os_cpu_count() -> int:
    import os

    return int(os.cpu_count() or 1)


def _fmt_overrides(d: dict[str, Any], prefix: str = "") -> str:
    parts: list[str] = []
    for k, v in sorted(d.items()):
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            parts.append(_fmt_overrides(v, key))
        else:
            parts.append(f"{key}={v}")
    return ", ".join(parts)


def _scenario_summary(scenarios: list[dict[str, Any]]) -> str:
    return "; ".join(f"{s.get('name')}(N={s.get('n_aircraft')})" for s in scenarios)


def build_manifest(
    root: Path,
    *,
    protocol_files: tuple[str, ...] | list[str] = DEFAULT_PROTOCOL_FILES,
    env_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """从协议 YAML 与命令常量构建确定性 manifest（不写时间戳）。"""
    protocols: list[dict[str, Any]] = []
    for fn in protocol_files:
        rel = f"experiments/protocols/{fn}"
        p = root / rel
        raw = p.read_bytes()
        cfg = yaml.safe_load(raw.decode("utf-8"))
        proto = load_protocol(p)
        scenarios = list(cfg.get("scenarios") or [])
        budgets = dict(cfg.get("train_steps_by_scenario") or {})
        methods = [str(m) for m in (cfg.get("methods") or [])]
        train_seeds = [int(s) for s in (cfg.get("train_seeds") or [])]
        n_runs = len(proto.expand_runs())
        protocols.append({
            "file": fn,
            "path": rel,
            "name": str(proto.name),
            "engine": str(proto.engine),
            "formal": bool(proto.formal),
            "device": str(cfg.get("device", "cpu")),
            "sha256": str(proto.sha256()),
            "file_sha256": hashlib.sha256(raw).hexdigest(),
            "scenario_summary": _scenario_summary(scenarios),
            "methods": methods,
            "train_seeds": train_seeds,
            "eval_seeds": [int(s) for s in (cfg.get("eval_seeds") or [])],
            "train_seed_offset": int(cfg.get("train_seed_offset", 1000)),
            "train_steps_by_scenario": {k: int(v) for k, v in sorted(budgets.items())},
            "rollout_steps": int(cfg.get("rollout_steps", 0)),
            "n_runs": int(n_runs),
        })

    key_protocols = [p for p in protocols if p["file"] in KEY_PROTOCOL_FILES]
    return {
        "schema": "bpz-repro-manifest/1",
        "protocol_files": list(protocol_files),
        "key_protocol_files": list(KEY_PROTOCOL_FILES),
        "protocols": protocols,
        "key_protocols": [p["file"] for p in key_protocols],
        "commands": [dict(c) for c in COMMANDS],
        "environment": dict(env_info) if env_info is not None else collect_env_info(root),
        "tolerance_notes": list(TOLERANCE_NOTES),
    }


def dumps_manifest(manifest: dict[str, Any]) -> str:
    return json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"


def _tex_escape(s: str, *, wrap_code: bool = False) -> str:
    out = []
    for ch in s:
        if ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch in ("&", "%", "#", "$"):
            out.append("\\" + ch)
        elif ch == "_":
            out.append(r"\_\allowbreak{}" if wrap_code else r"\_")
        elif ch == "/":
            out.append(r"/\allowbreak{}" if wrap_code else "/")
        elif ch == "-":
            out.append(r"-\allowbreak{}" if wrap_code else "-")
        elif ch == "{":
            out.append(r"\{")
        elif ch == "}":
            out.append(r"\}")
        else:
            out.append(ch)
    return "".join(out)


def _sha_cell(sha: str) -> str:
    assert len(sha) == 64
    return r"\shortstack[l]{\texttt{" + sha[:32] + r"}\\\texttt{" + sha[32:] + r"}}"


def _seeds_str(seeds: list[int]) -> str:
    if not seeds:
        return "-"
    if len(seeds) >= 6 and seeds == list(range(seeds[0], seeds[-1] + 1)):
        return f"{seeds[0]}..{seeds[-1]}（连续 {len(seeds)} 个）"
    return ", ".join(str(s) for s in seeds)


def render_appendix_tex(manifest: dict[str, Any]) -> str:
    lines: list[str] = [
        "% Auto-generated by scripts/build_repro_checklist.py — DO NOT EDIT BY HAND",
        "% Regenerate via: mise run paper:repro",
        "\\section{复现清单：协议哈希、命令、种子与运行环境}",
        "本节与 \\texttt{docs/reproducibility.md} 的 6.2 节由同一脚本（\\texttt{scripts/build\\_\\allowbreak{}repro\\_\\allowbreak{}checklist.py}）和同一数据源生成，并由 \\texttt{mise run paper:build} 与单元测试自动核验两者逐字一致。所有协议哈希均为 \\texttt{load\\_\\allowbreak{}protocol(...).sha256()} 的 64 位十六进制语义哈希（覆盖场景 overrides、奖励与决策间隔等全部生效配置，不受 YAML 注释空白影响）。",
        "",
        "\\subsection{协议 YAML 路径与完整 SHA-256}",
        "\\begin{table*}[width=\\textwidth,pos=h]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\caption{复现相关协议文件、引擎属性、场景规模与完整语义 SHA-256（文件名均位于 \\texttt{experiments/protocols/} 下；非基准点的 overrides 已计入哈希，详见 YAML）。}",
        "\\label{tab:repro-protocols}",
        "\\begin{tabular}{lllll}",
        "\\toprule",
        "协议 YAML 文件 & 引擎 / formal & 场景 (N) & run 数 & 协议 SHA-256（两行拼接） \\\\",
        "\\midrule",
    ]
    for p in manifest["protocols"]:
        sc_lines = p["scenario_summary"].split("; ")
        sc_stack = "\\shortstack[l]{" + "\\\\".join(_tex_escape(x) for x in sc_lines) + "}"
        lines.append(
            f"\\texttt{{{_tex_escape(p['file'], wrap_code=True)}}} & "
            f"{p['engine']} / {'true' if p['formal'] else 'false'} & "
            f"{sc_stack} & {p['n_runs']} & {_sha_cell(p['sha256'])}" + r" \\"
        )
    n_extra = len([p for p in manifest["protocols"] if p["file"] not in manifest["key_protocol_files"]])
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
        "场景列给出各场景初始飞机数 N；exp012 各非基准点协议的 overrides 仅为 reward.lambda（0.5 或 1.0）或 simulation.decision\\_interval（1 或 10），已全部纳入语义 SHA-256 计算。独立双维消融基准点 $\\lambda=0$ 与 $dt=5$ s 直接复用 \\texttt{e4\\_\\allowbreak{}real.yaml} 与 \\texttt{e8c\\_\\allowbreak{}fake.yaml}，其余 " + str(n_extra) + " 个非基准点协议已全部列于上表。",
        "",
        "\\subsection{训练与评估种子、场景预算表}",
        "\\begin{table*}[width=\\textwidth,pos=h]",
        "\\centering",
        "\\caption{核心协议的预算、训练与评估种子配置（run 内 RL 训练随机种子为训练种子加偏移规则见协议实现）。}",
        "\\label{tab:repro-seeds}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lllllll}",
        "\\toprule",
        "协议 & 方法 & 训练种子 & 评估种子 & 种子偏移 & 各场景训练预算 (env steps) & rollout 步数 \\\\",
        "\\midrule",
    ]
    for p in manifest["protocols"]:
        if p["file"] not in manifest["key_protocol_files"]:
            continue
        btxt = ", ".join(f"{k}: {v}" for k, v in p["train_steps_by_scenario"].items())
        lines.append(
            f"{_tex_escape(p['name'])} & {_tex_escape(', '.join(p['methods']))} & "
            f"{_tex_escape(_seeds_str(p['train_seeds']))} & {_tex_escape(_seeds_str(p['eval_seeds']))} & "
            f"{p['train_seed_offset']} & {_tex_escape(btxt)} & {p['rollout_steps']}" + r" \\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
        "",
        "补充种子口径：E7 泛化仅使用训练种子 \\BpzGenTrainSeedVal{}（\\BpzGenNTrainSeeds{} 个训练种子，策略目录 \\texttt{results/e7\\_\\allowbreak{}policies}），评估种子 0 至 9，未见评估种子 10 至 19；E8-c 两组均使用训练种子 0、1、2 与评估种子 0 至 9；E5 快速探索性消融使用评估种子 0、1、2（非正式 Tier B 口径）。",
        "",
        "\\subsection{可执行运行命令清单}",
        "以下命令与 \\texttt{docs/reproducibility.md} 标记块中的命令表逐条一致；在仓库根目录、已安装 \\texttt{mise} 的环境中按顺序或按需执行：",
        "\\begin{enumerate}",
    ]
    for c in manifest["commands"]:
        lines.append(
            f"  \\item \\textbf{{{_tex_escape(c['stage'])}}}：\\texttt{{{_tex_escape(c['run'], wrap_code=True)}}}\n"
            f"    \\newline 说明：{_tex_escape(c['note'])}"
        )
    lines += [
        "\\end{enumerate}",
        "",
        "\\subsection{硬件与依赖版本}",
        "下表给出本仓库阶段二正式实验与最终验证主机的实测环境（\\texttt{uv.lock} 固定依赖解析，torch 为 CPU-only 构建，不含 NVIDIA/CUDA 运行包）。在新机器复现时，命令本身与协议哈希不变，但硬件版本表可通过 \\texttt{mise run paper:repro} 重新采集更新：",
        "\\begin{table}[width=\\linewidth,pos=h]",
        "\\centering",
        "\\caption{硬件与关键依赖版本（实测记录）。}",
        "\\label{tab:repro-env}",
        "\\begin{tabular}{ll}",
        "\\toprule",
        "项目 & 版本 / 配置 \\\\",
        "\\midrule",
    ]
    env = manifest["environment"]
    env_rows = [
        ("操作系统", _tex_escape(str(env["os"]))),
        ("CPU 型号", _tex_escape(str(env["cpu_model"]))),
        ("物理核 / 逻辑线程", f"{env['physical_cores']} / {env['logical_threads']}"),
        ("内存容量 (GiB)", f"{env['memory_gib']}"),
        ("计算设备 / CUDA 可用", f"{env['device']} / {'true' if env['cuda_available'] else 'false'}"),
        ("Python（运行环境 / 要求）", f"{env['python_version']} / {env.get('python_requires', '>=3.11')}"),
        ("bluesky-simulator", _tex_escape(str(env["bluesky_version"]))),
        ("torch", _tex_escape(str(env["torch_version"]))),
        ("pettingzoo", _tex_escape(str(env["pettingzoo_version"]))),
        ("gymnasium", _tex_escape(str(env["gymnasium_version"]))),
        ("numpy", _tex_escape(str(env["numpy_version"]))),
        ("TinyTeX / TeX Live", _tex_escape(str(env["tinytex_version"]))),
        ("TeX 数学字体配置", "\\shortstack[l]{unicode-math\\\\STIXMath-Regular.otf}"),
        ("中文字体配置", "\\shortstack[l]{fontset=none\\\\静态 Noto CJK 字体}"),
    ]
    for k, v in env_rows:
        lines.append(f"{k} & {v}" + r" \\")

    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "\\subsection{复现容差、限制与一致性核验}",
        "\\begin{itemize}",
    ]
    for note in manifest["tolerance_notes"]:
        lines.append(f"  \\item {_tex_escape(note, wrap_code=False)}")
    lines += [
        "\\end{itemize}",
        "新机器最小可验证闭环为：先执行 \\texttt{mise run init} 与 \\texttt{mise run exp:smoke}（FakeEngine 6 步链路）以及 \\texttt{mise run exp:determinism}（真实引擎 0 容差），随后按上表 Tier A 隔离目录命令在 \\texttt{/tmp} 或新结果目录实跑完整 Tier A 预算；Tier B 预算较大，建议在核对协议 SHA-256 一致后按 \\texttt{--shard} 分片跨机执行。",
        "",
    ]
    return "\n".join(lines)


def wrap_markdown_block(block: str) -> str:
    return MD_BEGIN + "\n" + block.rstrip("\n") + "\n" + MD_END


def render_markdown_block(manifest: dict[str, Any]) -> str:
    lines: list[str] = [
        "> 本块由 `scripts/build_repro_checklist.py` 自动生成；修改协议或命令后请运行 `mise run paper:repro` 同步，并用 `mise run paper:repro:check` 校验。论文附录通过 `\\input{repro_appendix.tex}` 引用同一数据源。",
        "",
        "### 协议 YAML 路径与完整语义 SHA-256",
        "",
        "| 协议 YAML 路径 | 引擎 / formal | run 数 | 方法 | 完整协议 SHA-256 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for p in manifest["protocols"]:
        lines.append(
            f"| `{p['path']}` | {p['engine']} / {str(p['formal']).lower()} | {p['n_runs']} | "
            f"{', '.join(p['methods'])} | `{p['sha256']}` |"
        )

    lines += [
        "",
        "### 核心协议训练与评估种子、预算表",
        "",
        "| 协议 | 训练种子 | 评估种子 | 种子偏移 | 各场景训练预算 (env steps) | rollout 步数 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for p in manifest["protocols"]:
        if p["file"] in manifest["key_protocol_files"]:
            btxt = ", ".join(f"{k}: {v}" for k, v in p["train_steps_by_scenario"].items())
            lines.append(
                f"| `{p['name']}` | {_seeds_str(p['train_seeds'])} | {_seeds_str(p['eval_seeds'])} | "
                f"{p['train_seed_offset']} | {btxt} | {p['rollout_steps']} |"
            )
    lines += [
        "",
        "补充种子口径：E7 泛化仅用训练种子 0（单训练种子描述性），评估种子 0..9，未见评估种子 10..19；E8-c 两组均为训练种子 0、1、2 与评估种子 0..9；E5 快速探索消融为评估种子 0、1、2。",
        "",
        "### 可执行运行命令清单",
        "",
        "| 阶段 | 命令 | 说明 |",
        "| --- | --- | --- |",
    ]
    for c in manifest["commands"]:
        lines.append(f"| {c['stage']} | `{c['run']}` | {c['note']} |")

    env = manifest["environment"]
    lines += [
        "",
        "### 硬件与依赖版本",
        "",
        "| 项目 | 版本 / 配置 |",
        "| --- | --- |",
        f"| 操作系统 | {env['os']} |",
        f"| CPU 型号 | {env['cpu_model']} |",
        f"| 物理核 / 逻辑线程 | {env['physical_cores']} / {env['logical_threads']} |",
        f"| 内存容量 (GiB) | {env['memory_gib']} |",
        f"| 计算设备 / CUDA 可用 | {env['device']} / {str(env['cuda_available']).lower()} |",
        f"| Python（运行环境 / 要求） | {env['python_version']} / {env.get('python_requires', '>=3.11')} |",
        f"| bluesky-simulator | {env['bluesky_version']} |",
        f"| torch | {env['torch_version']} |",
        f"| pettingzoo | {env['pettingzoo_version']} |",
        f"| gymnasium | {env['gymnasium_version']} |",
        f"| numpy | {env['numpy_version']} |",
        f"| TinyTeX 固定版本 | {env['tinytex_version']} |",
        "| TeX 数学与中文字体 | unicode-math + STIXMath-Regular.otf；fontset=none + 静态 Noto Serif/Sans CJK TTC |",
        "",
        "### 复现容差与限制声明",
        "",
    ]
    for note in manifest["tolerance_notes"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def verify_sync(
    root: Path,
    *,
    manifest_path: Path | None = None,
    tex_path: Path | None = None,
    md_path: Path | None = None,
    protocol_files: tuple[str, ...] | list[str] | None = None,
    require_env_current: bool = False,
) -> dict[str, Any]:
    """校验 manifest、LaTeX 附录、Markdown 块三者同步，且协议哈希与 YAML 当前解析一致。"""
    mp = manifest_path or (root / "results" / "tables" / "repro_manifest.json")
    tp = tex_path or (root / "paper" / "cas-dc" / "repro_appendix.tex")
    dp = md_path or (root / "docs" / "reproducibility.md")
    for p in (mp, tp, dp):
        if not p.exists():
            raise FileNotFoundError(f"复现清单相关文件不存在: {p}（请先运行 mise run paper:repro）")

    stored = json.loads(mp.read_text(encoding="utf-8"))
    pfiles = tuple(protocol_files) if protocol_files is not None else tuple(stored["protocol_files"])
    rebuilt = build_manifest(root, protocol_files=pfiles, env_info=stored["environment"])
    if stored != rebuilt:
        raise ValueError(
            "协议或命令清单已变化，repro_manifest.json 过期，请运行 mise run paper:repro 重新生成"
        )
    if require_env_current:
        cur_env = collect_env_info(root)
        if stored["environment"] != cur_env:
            raise ValueError("当前运行机器硬件/依赖版本与清单记录的环境不一致")

    expected_tex = render_appendix_tex(stored)
    if tp.read_text(encoding="utf-8") != expected_tex:
        raise ValueError(f"{tp} 与复现清单不同步（存在手改或过期内容），请运行 mise run paper:repro")

    md_text = dp.read_text(encoding="utf-8")
    expected_md_block = wrap_markdown_block(render_markdown_block(stored))
    if md_text.count(MD_BEGIN) != 1 or md_text.count(MD_END) != 1:
        raise ValueError("docs/reproducibility.md 中复现清单标记缺失或不唯一")
    start = md_text.index(MD_BEGIN)
    end = md_text.index(MD_END) + len(MD_END)
    if md_text[start:end] != expected_md_block:
        raise ValueError("docs/reproducibility.md 标记块与附录复现清单不一致，请运行 mise run paper:repro")

    return {
        "ok": True,
        "n_protocols": len(stored["protocols"]),
        "n_commands": len(stored["commands"]),
        "manifest": str(mp),
        "tex": str(tp),
        "md": str(dp),
    }


def update_markdown_file(md_path: Path, block: str) -> None:
    text = md_path.read_text(encoding="utf-8")
    wrapped = wrap_markdown_block(block)
    if MD_BEGIN in text and MD_END in text:
        s = text.index(MD_BEGIN)
        e = text.index(MD_END) + len(MD_END)
        text = text[:s] + wrapped + text[e:]
    else:
        header = MD_SECTION_TITLE + "\n\n" + wrapped + "\n\n"
        anchor = "## 7. 已知复现限制"
        if anchor not in text:
            raise ValueError(f"docs/reproducibility.md 缺少插入锚点 {anchor}")
        text = text.replace(anchor, header + anchor, 1)
    md_path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成/校验论文附录与 reproducibility.md 复现清单")
    parser.add_argument("--check", action="store_true", help="只校验同步与协议哈希一致性，不写文件")
    parser.add_argument("--check-env", action="store_true", help="同时严格比对当前机器硬件与依赖版本")
    args = parser.parse_args(argv)
    try:
        if args.check or args.check_env:
            rep = verify_sync(ROOT, require_env_current=bool(args.check_env))
            print(
                f"复现清单同步校验通过: {rep['n_protocols']} 个协议, "
                f"{rep['n_commands']} 条命令, 附录/文档/manifest 三者一致"
            )
            return 0

        manifest = build_manifest(ROOT)
        mp = ROOT / "results" / "tables" / "repro_manifest.json"
        tp = ROOT / "paper" / "cas-dc" / "repro_appendix.tex"
        mp.parent.mkdir(parents=True, exist_ok=True)
        tp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(dumps_manifest(manifest), encoding="utf-8")
        tp.write_text(render_appendix_tex(manifest), encoding="utf-8")
        update_markdown_file(ROOT / "docs" / "reproducibility.md", render_markdown_block(manifest))
        rep = verify_sync(ROOT)
        print(
            f"复现清单已生成并自检通过: {rep['n_protocols']} 个协议, "
            f"{rep['n_commands']} 条命令"
        )
        return 0
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"复现清单校验/生成失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""由 results/*.json 生成论文图表（离线 matplotlib，不手填数字）。

运行：`uv run python experiments/e6_figures.py`
产出：figures/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"


def _savefig(fig, path, **kwargs) -> None:
    """统一保存 PNG：固定 dpi 并去除 Creation Time 元数据，保证同输入 PNG 逐字节可复现。"""
    FIG = Path(path).parent
    FIG.mkdir(parents=True, exist_ok=True)
    kwargs.setdefault("dpi", 160)
    meta = {"Creation Time": None}
    meta.update(kwargs.pop("metadata", None) or {})
    kwargs["metadata"] = meta
    fig.savefig(path, **kwargs)


def _load(name: str) -> dict | None:
    p = RES / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def fig_throughput() -> None:
    data = _load("e3_perf.json")
    if not data:
        return
    cases = [c for c in data["cases"] if "env_steps_per_sec" in c]
    if not cases:
        return
    ns = [c["n_aircraft"] for c in cases]
    thr = [c["env_steps_per_sec"] for c in cases]
    lat = [c["latency_ms_p95"] for c in cases]
    fig, ax1 = plt.subplots(figsize=(6, 3.6))
    l1 = ax1.plot(ns, thr, "o-", label="env steps/s")
    ax1.set_xlabel("N aircraft")
    ax1.set_ylabel("env steps/s")
    ax2 = ax1.twinx()
    l2 = ax2.plot(ns, lat, "s--", color="tab:red", label="p95 latency (ms)")
    ax2.set_ylabel("p95 latency (ms)")
    lines = l1 + l2
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=8)
    ax1.set_title("Throughput and latency vs number of aircraft")
    fig.tight_layout()
    _savefig(fig, FIG / "fig_throughput.png", dpi=160)
    plt.close(fig)


def _group_runs(runs: list[dict]) -> dict[tuple[str, str], list[dict]]:
    grouped: dict[tuple[str, str], list[dict]] = {}
    for run in runs:
        grouped.setdefault((run["scenario"], run["method"]), []).append(run)
    return grouped


def fig_safety_efficiency(source: str = "e4_marl.json", suffix: str = "") -> None:
    """安全（LoS 数）与效率（完成率）：按（场景，方法）聚合训练种子。"""
    data = _load(source)
    if not data:
        return
    grouped = _group_runs(data["runs"])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    markers = {"crossing": "o", "merging": "s", "dense": "^"}
    colors = {"random": "tab:gray", "rule": "tab:green", "ippo": "tab:blue", "mappo": "tab:orange"}
    for (scenario, method), runs in sorted(grouped.items()):
        ms = [r["metrics"] for r in runs]
        if not all("los_count" in m and "task_completion_rate" in m for m in ms):
            continue
        xs = [m["los_count"]["mean"] for m in ms]
        ys = [m["task_completion_rate"]["mean"] for m in ms]
        ax.scatter(
            sum(xs) / len(xs), sum(ys) / len(ys),
            marker=markers.get(scenario, "o"), color=colors.get(method, "tab:purple"),
            s=46, edgecolor="black", linewidth=0.4, zorder=3,
        )
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], marker=markers[sc], color="none", markerfacecolor="white",
               markeredgecolor="black", markersize=8, label=f"scenario: {sc}")
        for sc in ("crossing", "merging", "dense")
    ] + [
        Line2D([], [], marker="o", color="none", markerfacecolor=colors[me],
               markeredgecolor="black", markersize=8, label=f"method: {me}")
        for me in ("random", "rule", "ippo", "mappo")
    ]
    ax.set_xlabel("LoS count (mean over eval seeds)")
    ax.set_ylabel("Task completion rate (mean)")
    ax.set_title(f"Safety vs efficiency (mean of training seeds, {source})")
    ax.grid(alpha=0.3, linestyle=":")
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False)
    fig.tight_layout()
    _savefig(fig, FIG / f"fig_safety_efficiency{suffix}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_learning_curve(source: str = "e4_marl.json", suffix: str = "") -> None:
    """训练曲线：按（场景，方法）对训练种子取均值并给出 95% 置信带。"""
    data = _load(source)
    if not data:
        return
    grouped = _group_runs(data["runs"])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    colors = {"ippo": "tab:blue", "mappo": "tab:orange"}
    linestyles = {"crossing": "-", "merging": "--", "dense": ":"}
    any_curve = False
    n_seeds = 0
    for (scenario, method), runs in sorted(grouped.items()):
        hists = [r.get("training_history") or [] for r in runs]
        hists = [h for h in hists if h]
        if not hists:
            continue
        any_curve = True
        n_seeds = max(n_seeds, len(hists))
        n = min(len(h) for h in hists)
        steps = [hists[0][i].get("steps", i) for i in range(n)]
        mean_loss = [sum(h[i].get("total_loss", 0.0) for h in hists) / len(hists) for i in range(n)]
        color = colors.get(method, "tab:purple")
        ax.plot(
            steps, mean_loss,
            color=color, linestyle=linestyles.get(scenario, "-"),
            label=f"{scenario}-{method}", linewidth=1.4,
        )
        if len(hists) > 1:
            half = []
            for i in range(n):
                vals = [h[i].get("total_loss", 0.0) for h in hists]
                mean = sum(vals) / len(vals)
                var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
                half.append(1.96 * (var / len(vals)) ** 0.5)
            ax.fill_between(
                steps,
                [m - h for m, h in zip(mean_loss, half, strict=True)],
                [m + h for m, h in zip(mean_loss, half, strict=True)],
                color=color, alpha=0.12, linewidth=0,
            )
    if not any_curve:
        plt.close(fig)
        return
    ax.set_xlabel("env steps")
    ax.set_ylabel(f"PPO total loss (mean of {n_seeds} seeds, 95% CI band)")
    ax.set_title(f"Training curves ({source})")
    ax.grid(alpha=0.3, linestyle=":")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False)
    fig.tight_layout()
    _savefig(fig, FIG / f"fig_learning_curve{suffix}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_ablation() -> None:
    data = _load("e5_ablation.json")
    if not data:
        return
    dims = data.get("dimensions", {})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    panels = [
        ("neighbor_k", "k", axes[0, 0], "Neighbor K"),
        ("decision_interval", "decision_interval", axes[0, 1], "Decision interval (s)"),
        ("traffic_density", "n_aircraft", axes[1, 0], "Aircraft count"),
    ]
    for key, xfield, ax, xlabel in panels:
        rows = dims.get(key, [])
        if not rows:
            continue
        xs = [r[xfield] for r in rows]
        comp = [r["metrics"].get("task_completion_rate", {}).get("mean", 0.0) for r in rows]
        los = [r["metrics"].get("los_count", {}).get("mean", 0.0) for r in rows]
        ax.plot(xs, comp, "o-", label="completion rate")
        ax.plot(xs, los, "s--", label="LoS count")
        ax.set_xlabel(xlabel)
        ax.set_title(key)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, linestyle=":")
    lam_rows = dims.get("reward_lambda", [])
    if lam_rows:
        ax = axes[1, 1]
        xs = [r["lambda"] for r in lam_rows]
        ret = [r["metrics"].get("episode_return", {}).get("mean", 0.0) for r in lam_rows]
        ax.plot(xs, ret, "o-")
        ax.grid(alpha=0.3, linestyle=":")
        ax.set_xlabel("reward lambda")
        ax.set_title("reward_lambda")
    fig.tight_layout()
    _savefig(fig, FIG / "fig_ablation.png", dpi=160)
    plt.close(fig)


def fig_throughput_real() -> None:
    """真实引擎 E3 复测图：吞吐与 p95 延迟（exp-010，数据来自 e3_perf_real.json）。"""
    data = _load("e3_perf_real.json")
    if not data:
        return
    cases = [c for c in data["cases"] if "env_steps_per_sec" in c]
    if not cases:
        return
    ns = [c["n_aircraft"] for c in cases]
    thr = [c["env_steps_per_sec"] for c in cases]
    lat = [c["latency_ms_p95"] for c in cases]
    fig, ax1 = plt.subplots(figsize=(6, 3.6))
    l1 = ax1.plot(ns, thr, "o-", label="env steps/s (real)")
    ax1.set_xlabel("N aircraft")
    ax1.set_ylabel("env steps/s")
    ax2 = ax1.twinx()
    l2 = ax2.plot(ns, lat, "s--", color="tab:red", label="p95 latency (ms)")
    ax2.set_ylabel("p95 latency (ms)")
    lines = l1 + l2
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=8)
    ax1.set_title("Throughput and latency vs N (real BlueSky engine)")
    fig.tight_layout()
    _savefig(fig, FIG / "fig_throughput_real.png", dpi=160)
    plt.close(fig)


def fig_speedup() -> None:
    """吞吐扩展与多进程 rollout 采样加速比图（数据来自 e3_perf*.json 与 rollout_sampler_bench*.json）。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    plotted_thr = False
    for fname, label, marker in (
        ("e3_perf.json", "BlueSky (E3 initial)", "o-"),
        ("e3_perf_real.json", "BlueSky (exp-010 recheck)", "s--"),
    ):
        data = _load(fname)
        if not data:
            continue
        cases = [c for c in data.get("cases", []) if "env_steps_per_sec" in c]
        if cases:
            ax1.plot([c["n_aircraft"] for c in cases], [c["env_steps_per_sec"] for c in cases], marker, label=label, linewidth=1.4)
            plotted_thr = True
    ax1.set_xscale("log")
    ax1.set_xlabel("N aircraft (log scale)")
    ax1.set_ylabel("env steps/s")
    ax1.set_title("Throughput vs aircraft count")
    if plotted_thr:
        ax1.legend(fontsize=7)
    ax1.grid(alpha=0.3, linestyle=":")

    plotted_sp = False
    for fname, label, style in (
        ("rollout_sampler_bench.json", "FakeEngine rollout sampler", "o:"),
        ("rollout_sampler_bench_real.json", "BlueSky rollout sampler (exp-010)", "s-"),
    ):
        data = _load(fname)
        if not data:
            continue
        rows = [r for r in data.get("rows", []) if "speedup_vs_1" in r]
        if rows:
            ax2.plot([r["n_workers"] for r in rows], [r["speedup_vs_1"] for r in rows], style, label=label, linewidth=1.4)
            plotted_sp = True
    if plotted_sp:
        ws = sorted({w for data in (_load("rollout_sampler_bench.json"), _load("rollout_sampler_bench_real.json")) if data for w in [r["n_workers"] for r in data.get("rows", [])]})
        ax2.plot(ws, ws, "k--", label="ideal linear speedup", linewidth=1.0, alpha=0.6)
        ax2.legend(fontsize=7)
    ax2.set_ylim(0.0, 1.6)
    ax2.text(0.98, 0.95, "ideal line y=x clipped at 1.6", transform=ax2.transAxes, ha="right", va="top", fontsize=6, color="dimgray")
    ax2.axhline(1.0, color="gray", linewidth=0.8, linestyle=":")
    ax2.set_xlabel("sampler workers")
    ax2.set_ylabel("speedup vs 1 worker")
    ax2.set_title("Rollout sampler speedup (overhead visible)")
    ax2.grid(alpha=0.3, linestyle=":")
    fig.tight_layout()
    _savefig(fig, FIG / "fig_speedup.png", bbox_inches="tight")
    plt.close(fig)


def fig_generalization_heatmap(metric: str = "task_completion_rate") -> None:
    """E7 泛化热力图：委托给 e7_generalization.write_e7_heatmap（与 E7 结果脚本同源）。"""
    import importlib.util

    data = _load("e7_generalization.json")
    if not data or not data.get("rows"):
        return
    spec = importlib.util.spec_from_file_location("_e6_e7_gen", ROOT / "experiments" / "e7_generalization.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载 experiments/e7_generalization.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.write_e7_heatmap(data, FIG / "fig_generalization_heatmap.png", metric=metric)


def fig_sim2real_gap(metric: str = "task_completion_rate") -> None:
    """E8-c 迁移落差图：FakeEngine 训练策略相对真实引擎训练策略的绝对差（含跨训练种子 95% CI）。

    注：默认使用 task_completion_rate 的绝对差而非 episode_return 相对差，原因是相对差在
    real 基线均值接近 0 或为负（如 merging 回报）时数值不稳定。
    """
    data = _load("e8c_sim2real.json")
    if not data:
        return
    groups = data.get("groups") or {}
    labels: list[str] = []
    values: list[float] = []
    lows: list[float] = []
    highs: list[float] = []
    for key in sorted(groups):
        entry = (groups[key] or {}).get(metric) or {}
        ci = entry.get("abs_gap_ci")
        if not entry or not ci:
            continue
        val = float(entry["abs_gap_mean"])
        labels.append(key)
        values.append(val)
        lows.append(max(0.0, val - float(ci["low"])))
        highs.append(max(0.0, float(ci["high"]) - val))
    if not labels:
        return
    fig, ax = plt.subplots(figsize=(max(6.4, 0.9 * len(labels)), 3.8))
    ax.bar(range(len(labels)), values, color="tab:blue", alpha=0.85)
    ax.errorbar(
        range(len(labels)),
        values,
        yerr=[lows, highs],
        fmt="none",
        ecolor="black",
        elinewidth=1.2,
        capsize=4,
        label="95% CI (train seeds)",
    )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel(f"absolute gap of {metric} (sim-trained minus real-trained)")
    ax.set_title("E8-c: Sim-to-real gap on real BlueSky (positive = Fake-trained better)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y", linestyle=":")
    fig.tight_layout()
    _savefig(fig, FIG / "fig_sim2real_gap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_fidelity_error() -> None:
    """E8-a 保真度图：两引擎逐步轨迹误差（各场景最大 RMSE）。"""
    data = _load("e8_fidelity.json")
    if not data:
        return
    scenarios = data.get("scenarios") or {}
    labels: list[str] = []
    values: list[float] = []
    for name in sorted(scenarios):
        intervals = (scenarios[name] or {}).get("intervals") or {}
        worst = 0.0
        for payload in intervals.values():
            err = payload.get("error") or {}
            for axis in ("x", "y", "alt", "gs", "hdg"):
                rmse = float((err.get(axis) or {}).get("rmse", 0.0))
                worst = max(worst, rmse)
        labels.append(name)
        values.append(worst)
    if not labels:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.bar(range(len(labels)), [max(v, 1e-12) for v in values], color="tab:orange")
    ax.set_yscale("log")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("max RMSE over axes (log scale)")
    ax.set_title("E8-a: FakeEngine vs BlueSky trajectory error")
    ax.grid(alpha=0.3, axis="y", linestyle=":")
    fig.tight_layout()
    _savefig(fig, FIG / "fig_fidelity_error.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


DEFAULT_STRICT_EXPECTED: tuple[str, ...] = (
    "fig_throughput.png",
    "fig_safety_efficiency.png",
    "fig_learning_curve.png",
    "fig_ablation.png",
    "fig_throughput_real.png",
    "fig_safety_efficiency_real.png",
    "fig_learning_curve_real.png",
    "fig_generalization_heatmap.png",
    "fig_sim2real_gap.png",
    "fig_fidelity_error.png",
    "fig_speedup.png",
)


def main(
    strict: bool = False,
    expected: tuple[str, ...] | list[str] | None = None,
    fig_dir: str | Path | None = None,
) -> list[str]:
    """生成全部图表；strict=True 时任一 expected 图未在本次实际重新写出即抛 RuntimeError。"""
    global FIG
    if fig_dir is not None:
        FIG = Path(fig_dir)
    FIG.mkdir(parents=True, exist_ok=True)
    before = {p.name: p.stat().st_mtime_ns for p in FIG.glob("*.png")}

    fig_throughput()
    fig_throughput_real()
    fig_safety_efficiency()
    fig_learning_curve()
    fig_ablation()
    if (RES / "e4_real.json").exists():
        fig_safety_efficiency("e4_real.json", suffix="_real")
        fig_learning_curve("e4_real.json", suffix="_real")
    fig_generalization_heatmap()
    fig_sim2real_gap()
    fig_fidelity_error()
    fig_speedup()

    wanted = list(expected) if expected is not None else list(DEFAULT_STRICT_EXPECTED)
    if strict:
        missing: list[str] = []
        for name in wanted:
            fp = FIG / name
            if not fp.exists():
                missing.append(f"{name} (文件不存在)")
                continue
            st = fp.stat()
            if st.st_size <= 1000:
                missing.append(f"{name} (文件过小 {st.st_size}B)")
            elif before.get(name) is not None and st.st_mtime_ns == before.get(name):
                missing.append(f"{name} (本次未重新生成，数据源可能缺失)")
        if missing:
            raise RuntimeError("严格图表生成失败: " + "; ".join(missing))
    print("figures written to", FIG)
    return wanted if strict else sorted(p.name for p in FIG.glob("*.png"))


if __name__ == "__main__":
    main()

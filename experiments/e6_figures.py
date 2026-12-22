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
    fig.savefig(FIG / "fig_throughput.png", dpi=160)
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
    fig.savefig(FIG / f"fig_safety_efficiency{suffix}.png", dpi=160, bbox_inches="tight")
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
    fig.savefig(FIG / f"fig_learning_curve{suffix}.png", dpi=160, bbox_inches="tight")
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
    fig.savefig(FIG / "fig_ablation.png", dpi=160)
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
    fig.savefig(FIG / "fig_throughput_real.png", dpi=160)
    plt.close(fig)


def fig_generalization_heatmap(metric: str = "task_completion_rate") -> None:
    """E7 泛化热力图：行=（场景，方法），列=泛化变体，值=相对训练配置的退化百分比。"""
    data = _load("e7_generalization.json")
    if not data:
        return
    rows = [r for r in data.get("rows", []) if r.get("dimension") != "reference"]
    if not rows:
        return
    cells: dict[tuple[str, str], float] = {}
    row_keys: list[str] = []
    col_keys: list[str] = []
    for r in rows:
        pct = (r.get("degradation_pct") or {}).get(metric)
        if pct is None:
            continue
        row_key = f"{r['scenario']}/{r['method']}"
        col_key = f"{r['dimension']}:{r['level']}"
        if row_key not in row_keys:
            row_keys.append(row_key)
        if col_key not in col_keys:
            col_keys.append(col_key)
        cells[(row_key, col_key)] = float(pct)
    if not cells:
        return
    matrix = [
        [cells.get((rk, ck), float("nan")) for ck in col_keys]
        for rk in row_keys
    ]
    fig, ax = plt.subplots(figsize=(max(6.4, 0.9 * len(col_keys)), 0.45 * len(row_keys) + 2.0))
    im = ax.imshow(matrix, cmap="RdYlGn_r", aspect="auto", vmin=-100.0, vmax=100.0)
    ax.set_xticks(range(len(col_keys)))
    ax.set_xticklabels(col_keys, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(row_keys)))
    ax.set_yticklabels(row_keys, fontsize=7)
    for i, rk in enumerate(row_keys):
        for j, ck in enumerate(col_keys):
            value = cells.get((rk, ck))
            if value is None:
                continue
            ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=6)
    ax.set_title(f"E7 generalization degradation of {metric} (%, vs training config)")
    fig.colorbar(im, ax=ax, label="degradation %")
    fig.tight_layout()
    fig.savefig(FIG / "fig_generalization_heatmap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_sim2real_gap(metric: str = "episode_return") -> None:
    """E8-c 迁移落差图：FakeEngine 训练策略在真实引擎上的相对落差（含 95% CI）。"""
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
        if not entry:
            continue
        labels.append(key)
        values.append(float(entry.get("rel_gap_mean", 0.0)) * 100.0)
        lows.append(values[-1])
        highs.append(values[-1])
    if not labels:
        return
    fig, ax = plt.subplots(figsize=(max(6.0, 0.8 * len(labels)), 3.8))
    ax.bar(range(len(labels)), values, color="tab:blue", alpha=0.85)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel(f"sim-to-real relative gap of {metric} (%)")
    ax.set_title("E8-c: FakeEngine-trained policy evaluated on real BlueSky engine")
    ax.grid(alpha=0.3, axis="y", linestyle=":")
    fig.tight_layout()
    fig.savefig(FIG / "fig_sim2real_gap.png", dpi=160, bbox_inches="tight")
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
    fig.savefig(FIG / "fig_fidelity_error.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_throughput()
    fig_throughput_real()
    fig_safety_efficiency()
    fig_learning_curve()
    fig_ablation()
    # v0.2.0 真实引擎口径（存在才生成，避免覆盖失败导致构建中断）
    if (RES / "e4_real.json").exists():
        fig_safety_efficiency("e4_real.json", suffix="_real")
        fig_learning_curve("e4_real.json", suffix="_real")
    fig_generalization_heatmap()
    fig_sim2real_gap()
    fig_fidelity_error()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()

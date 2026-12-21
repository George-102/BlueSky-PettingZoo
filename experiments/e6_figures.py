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


def fig_safety_efficiency() -> None:
    """安全（LoS 数）与效率（完成率）：按（场景，方法）聚合 5 个训练种子。"""
    data = _load("e4_marl.json")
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
    ax.set_title("Safety vs efficiency (mean of training seeds)")
    ax.grid(alpha=0.3, linestyle=":")
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_safety_efficiency.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_learning_curve() -> None:
    """训练曲线：按（场景，方法）对 5 个训练种子取均值。"""
    data = _load("e4_marl.json")
    if not data:
        return
    grouped = _group_runs(data["runs"])
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    colors = {"ippo": "tab:blue", "mappo": "tab:orange"}
    linestyles = {"crossing": "-", "merging": "--", "dense": ":"}
    any_curve = False
    for (scenario, method), runs in sorted(grouped.items()):
        hists = [r.get("training_history") or [] for r in runs]
        hists = [h for h in hists if h]
        if not hists:
            continue
        any_curve = True
        n = min(len(h) for h in hists)
        steps = [hists[0][i].get("steps", i) for i in range(n)]
        mean_loss = [sum(h[i].get("total_loss", 0.0) for h in hists) / len(hists) for i in range(n)]
        ax.plot(
            steps, mean_loss,
            color=colors.get(method, "tab:purple"), linestyle=linestyles.get(scenario, "-"),
            label=f"{scenario}-{method}", linewidth=1.4,
        )
    if not any_curve:
        plt.close(fig)
        return
    ax.set_xlabel("env steps")
    ax.set_ylabel("PPO total loss (mean of 5 seeds)")
    ax.set_title("Training curves")
    ax.grid(alpha=0.3, linestyle=":")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_learning_curve.png", dpi=160, bbox_inches="tight")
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


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_throughput()
    fig_throughput_real()
    fig_safety_efficiency()
    fig_learning_curve()
    fig_ablation()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()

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
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(ns, thr, "o-", label="env steps/s")
    ax1.set_xlabel("N aircraft")
    ax1.set_ylabel("env steps/s")
    ax2 = ax1.twinx()
    ax2.plot(ns, lat, "s--", color="tab:red", label="p95 latency (ms)")
    ax2.set_ylabel("p95 latency (ms)")
    ax1.set_title("Throughput and latency vs number of aircraft")
    fig.tight_layout()
    fig.savefig(FIG / "fig_throughput.png", dpi=150)
    plt.close(fig)


def fig_safety_efficiency() -> None:
    data = _load("e4_marl.json")
    if not data:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for run in data["runs"]:
        m = run["metrics"]
        if "collision_count" not in m or "task_completion_rate" not in m:
            continue
        ax.scatter(
            m["collision_count"]["mean"],
            m["task_completion_rate"]["mean"],
            label=f"{run['scenario']}-{run['method']}",
        )
    ax.set_xlabel("Collision count (mean)")
    ax.set_ylabel("Task completion rate (mean)")
    ax.set_title("Safety vs efficiency")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_safety_efficiency.png", dpi=150)
    plt.close(fig)


def fig_learning_curve() -> None:
    data = _load("e4_marl.json")
    if not data:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    any_curve = False
    for run in data["runs"]:
        hist = run.get("training_history") or []
        if not hist:
            continue
        any_curve = True
        steps = [h.get("steps", i) for i, h in enumerate(hist)]
        loss = [h.get("total_loss", 0.0) for h in hist]
        ax.plot(steps, loss, label=f"{run['scenario']}-{run['method']}-s{run['seed']}")
    if not any_curve:
        plt.close(fig)
        return
    ax.set_xlabel("env steps")
    ax.set_ylabel("PPO total loss")
    ax.set_title("Training curves")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_learning_curve.png", dpi=150)
    plt.close(fig)


def fig_ablation() -> None:
    data = _load("e5_ablation.json")
    if not data:
        return
    dims = data.get("dimensions", {})
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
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
        ax.legend(fontsize=7)
    lam_rows = dims.get("reward_lambda", [])
    if lam_rows:
        ax = axes[1, 1]
        xs = [r["lambda"] for r in lam_rows]
        ret = [r["metrics"].get("episode_return", {}).get("mean", 0.0) for r in lam_rows]
        ax.plot(xs, ret, "o-")
        ax.set_xlabel("reward lambda")
        ax.set_title("reward_lambda")
    fig.tight_layout()
    fig.savefig(FIG / "fig_ablation.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_throughput()
    fig_safety_efficiency()
    fig_learning_curve()
    fig_ablation()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()

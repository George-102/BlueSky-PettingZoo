"""报表与图表统一入口（stats-003）：表 + 图 + 一致性校验。

流程：从结果 JSON 构建统计表 → 生成全部图表 → 逐格一致性校验。任一步失败
即非零退出，paper:build 联动时确保图表与数据同源。

用法：
    uv run python experiments/report.py results/e4_real.json
    mise run exp:report
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
METRICS = [
    "episode_return",
    "task_completion_rate",
    "collision_count",
    "los_count",
    "conflict_rate",
    "avg_flight_time",
    "min_separation_h",
]


def _load_module(rel: str, name: str) -> Any:
    path = ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载模块: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_tables(result_path: str | Path, out_dir: str | Path) -> dict[str, Any]:
    """从结果 JSON 构建统计表并落盘，返回表对象。"""
    stats = _load_module("experiments/stats.py", "_report_stats")
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    table = stats.build_table(result, METRICS)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "stats_table.json").write_text(
        json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    significance = stats.build_significance_table(result, METRICS)
    (out / "significance_table.json").write_text(
        json.dumps(significance, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    table["significance_rows"] = len(significance.get("rows", []))
    _write_csv(out / "main_table.csv", table["rows"])
    _write_csv(out / "significance_table.csv", significance.get("rows", []))
    latex_macros = _load_module("experiments/latex_macros.py", "_report_latex_macros")
    (out / "e4_real_macros.tex").write_text(
        latex_macros.render_macros_tex(table), encoding="utf-8"
    )
    return table


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})


REQUIRED_FIGURES: tuple[str, ...] = (
    "fig_learning_curve.png",
    "fig_learning_curve_real.png",
    "fig_safety_efficiency.png",
    "fig_safety_efficiency_real.png",
    "fig_generalization_heatmap.png",
    "fig_throughput.png",
    "fig_throughput_real.png",
    "fig_speedup.png",
    "fig_sim2real_gap.png",
    "fig_fidelity_error.png",
    "fig_ablation.png",
)


def _run_e6_strict(target_fig_dir: Path, expected: tuple[str, ...]) -> None:
    e6 = _load_module("experiments/e6_figures.py", "_report_e6")
    e6.main(strict=True, expected=expected, fig_dir=target_fig_dir)


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_figures(
    required: tuple[str, ...] = REQUIRED_FIGURES,
    *,
    fig_dir: str | Path | None = None,
    paper_fig_dir: str | Path | None = None,
) -> list[str]:
    """严格从 results/*.json 重新生成必需图表，同步到论文目录并校验逐字节一致。

    任一必需图缺失、未在本次刷新或同步不一致时抛 RuntimeError（stats-003）。
    """
    import shutil

    src_dir = Path(fig_dir) if fig_dir is not None else ROOT / "figures"
    dst_dir = Path(paper_fig_dir) if paper_fig_dir is not None else ROOT / "paper" / "cas-dc" / "figures"
    before = {name: (src_dir / name).stat().st_mtime_ns for name in required if (src_dir / name).exists()}

    _run_e6_strict(src_dir, tuple(required))

    problems: list[str] = []
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in required:
        src = src_dir / name
        if not src.exists() or src.stat().st_size <= 1000:
            problems.append(f"{name} 未生成或文件过小")
            continue
        if src.stat().st_mtime_ns == before.get(name):
            problems.append(f"{name} 本次未刷新")
            continue
        dst = dst_dir / name
        shutil.copy2(src, dst)
        if _sha256_file(src) != _sha256_file(dst):
            problems.append(f"{name} 同步到 {dst} 后哈希不一致")
    if problems:
        raise RuntimeError("图表严格生成/同步失败: " + "; ".join(problems))
    return list(required)


def run(
    result_path: str | Path,
    *,
    tmp_out: str | Path | None = None,
    protocol_path: str | Path | None = None,
    meta_path: str | Path | None = None,
    run_root: str | Path | None = None,
) -> dict[str, Any]:
    """完整流程：协议/结果完整性校验 → 表 → 图 → 一致性校验。

    提供 ``protocol_path`` / ``meta_path`` 时先执行 stats-002 校验；校验失败直接抛 ValueError，
    在创建表目录、写任何表或生成任何图之前终止。
    """
    result = Path(result_path)
    if not result.exists():
        raise FileNotFoundError(f"结果文件不存在: {result}")
    if protocol_path is not None or meta_path is not None:
        if protocol_path is None or meta_path is None:
            raise ValueError("protocol_path 与 meta_path 必须同时提供（或都不提供）")
        checker = _load_module("experiments/check_results.py", "_report_check_results")
        checker.validate(protocol_path, result, meta_path, run_root)
    out = Path(tmp_out) if tmp_out is not None else result.parent / "tables"
    table = build_tables(result, out)

    # paper-002：附加结果表（E3/E7/E8/FakeE4/显著性/确定性）与合并宏，写入 results/tables
    latex_macros = _load_module("experiments/latex_macros.py", "_report_latex_macros_combined")
    paper_extra = _load_module("experiments/paper_extra.py", "_report_paper_extra")
    extra = paper_extra.build_extra_tables(ROOT / "results")
    (out / "paper_extra_tables.json").write_text(
        json.dumps(extra, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_csv(out / "e3_real_table.csv", extra["e3"]["recheck_cases"])
    _write_csv(out / "e7_density_paper.csv", extra["e7"]["density_rows"])
    _write_csv(out / "e8_fidelity_table.csv", extra["e8"]["rows"])
    _write_csv(out / "sig_key_comparisons.csv", extra["sig"]["key_comparisons"])
    extra_values = paper_extra.expected_extra_macro_values(extra)
    combined_macros_tex = latex_macros.render_macros_tex(
        table,
        source_label="results/tables/stats_table.json + results/tables/paper_extra_tables.json",
        extra_values=extra_values,
    )
    (out / "e4_real_macros.tex").write_text(combined_macros_tex, encoding="utf-8")

    numbers_tex = ""
    if tmp_out is None:
        paper_numbers = ROOT / "paper" / "cas-dc" / "numbers.tex"
        paper_numbers.parent.mkdir(parents=True, exist_ok=True)
        paper_numbers.write_text(combined_macros_tex, encoding="utf-8")
        numbers_tex = str(paper_numbers)
    stats = _load_module("experiments/stats.py", "_report_stats_check")
    consistency = stats.verify_consistency(result, out / "stats_table.json", strict=True)
    figures = generate_figures()
    if not set(REQUIRED_FIGURES).issubset(set(figures)):
        raise RuntimeError(f"必需图表未齐全: 缺 {sorted(set(REQUIRED_FIGURES) - set(figures))}")
    manifest_rows = []
    for name in REQUIRED_FIGURES:
        src = ROOT / "figures" / name
        dst = ROOT / "paper" / "cas-dc" / "figures" / name
        if not dst.exists() or _sha256_file(src) != _sha256_file(dst):
            raise RuntimeError(f"图表 {name} 未与 paper/cas-dc/figures 保持同源一致")
        manifest_rows.append({"file": name, "sha256": _sha256_file(src), "bytes": src.stat().st_size, "synced": True})
    manifest_path = out / "figures_manifest.json"
    manifest_path.write_text(
        json.dumps({"figures": manifest_rows}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "result": str(result),
        "table": str(out / "stats_table.json"),
        "significance_table": str(out / "significance_table.json"),
        "rows": len(table.get("rows", [])),
        "significance_rows": int(table.get("significance_rows", 0)),
        "consistency": consistency,
        "figures": figures,
        "figures_manifest": str(manifest_path),
        "macros_tex": str(out / "e4_real_macros.tex"),
        "numbers_tex": numbers_tex,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="报表与图表统一生成（stats-003）")
    parser.add_argument("result", help="结果 JSON 路径")
    parser.add_argument("--out", default="", help="统计表输出目录")
    parser.add_argument("--protocol", default="", help="协议 YAML（提供则先做 stats-002 校验）")
    parser.add_argument("--meta", default="", help="run_meta JSON")
    parser.add_argument("--run-root", default="", help="run 目录根")
    args = parser.parse_args(argv)
    try:
        report = run(
            args.result,
            tmp_out=args.out or None,
            protocol_path=args.protocol or None,
            meta_path=args.meta or None,
            run_root=args.run_root or None,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"报表生成失败: {exc}")
        return 1
    print(
        f"报表完成: {report['rows']} 行, "
        f"{report['significance_rows']} 组显著性比较, "
        f"一致性 {report['consistency']['cells']} 格通过, "
        f"{len(report['figures'])} 张图"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

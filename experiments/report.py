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


def generate_figures() -> list[str]:
    """从 results/*.json 生成全部论文图表，返回生成的图文件名。"""
    e6 = _load_module("experiments/e6_figures.py", "_report_e6")
    e6.main()
    after = {p.name for p in (ROOT / "figures").glob("*.png")}
    return sorted(after)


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
    stats = _load_module("experiments/stats.py", "_report_stats_check")
    consistency = stats.verify_consistency(result, out / "stats_table.json", strict=True)
    figures = generate_figures()
    return {
        "result": str(result),
        "table": str(out / "stats_table.json"),
        "significance_table": str(out / "significance_table.json"),
        "rows": len(table.get("rows", [])),
        "significance_rows": int(table.get("significance_rows", 0)),
        "consistency": consistency,
        "figures": figures,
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

"""报表与论文数字一致性校验（stats-004）。

两层宏机制：
1. 兼容旧版 ``\\bpznumber{场景}{方法}{指标}{字段}{数值}`` 宏逐格比对；
2. 正式机制：report.py 通过 ``experiments/latex_macros.py`` 从统计表生成
   ``results/tables/e4_real_macros.tex`` 并同步到 ``paper/cas-dc/numbers.tex``，
   论文正文与标记表格（% BPZ_TABLE_BEGIN / % BPZ_TABLE_END）只引用 ``\\Bpz...`` 宏。

``mise run stats:verify`` 全链路执行：
results JSON 重算统计表逐格比对 → 宏定义文件与表重算比对（带文件行号）→
``numbers.tex`` 与生成文件字节一致 → ``main.tex`` 所有 \\Bpz 宏均已定义、
标记表格块内无手写小数、使用宏数量达标。不一致时列出位置并以非零码退出。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.latex_macros import combine_macro_values, expected_macro_values  # noqa: E402

DEFAULT_FORBIDDEN_TEX: tuple[str, ...] = (
    "5 训练种子",
    "20 评估种子",
    "0.99 / 0.89 / 0.93",
    "\\times",
    "本节图表与剩余分析在 paper-002 全面刷新",
)

MACRO_RE = re.compile(
    r"\\bpznumber\{([^}]*)\}\{([^}]*)\}\{([^}]*)\}\{([^}]*)\}\{([^}]*)\}"
)
DEF_MACRO_RE = re.compile(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}")
USED_MACRO_RE = re.compile(r"\\(Bpz[A-Za-z]+)")
RAW_DECIMAL_RE = re.compile(r"\d+\.\d+")


def extract_macros(tex: str) -> list[dict[str, Any]]:
    """从 LaTeX 源码提取所有 \\bpznumber 宏（兼容旧测试）。"""
    out: list[dict[str, Any]] = []
    for match in MACRO_RE.finditer(tex):
        scenario, method, metric, field, raw = match.groups()
        try:
            value = float(raw.strip())
        except ValueError:
            value = float("nan")
        out.append({
            "scenario": scenario.strip(),
            "method": method.strip(),
            "metric": metric.strip(),
            "field": field.strip(),
            "value": value,
            "raw": match.group(0),
        })
    return out


def verify_macros(table: dict[str, Any], macros: list[dict[str, Any]]) -> dict[str, Any]:
    """逐宏比对表内数字；不一致抛 ValueError 并列出位置（兼容旧测试）。"""
    index = {
        (r.get("scenario"), r.get("method"), r.get("metric")): r
        for r in table.get("rows", [])
    }
    problems: list[str] = []
    for macro in macros:
        key = (macro["scenario"], macro["method"], macro["metric"])
        row = index.get(key)
        if row is None:
            problems.append(f"{key}: 表中无对应行")
            continue
        expected = row.get(macro["field"])
        got = macro["value"]
        if expected is None or not (abs(float(expected) - got) <= 1e-4 * max(1.0, abs(float(expected)))):
            problems.append(
                f"{key}.{macro['field']}: 论文={got} 表={expected}"
            )
    if problems:
        raise ValueError("论文数字不一致:\n  - " + "\n  - ".join(problems))
    return {"ok": True, "checked": len(macros)}


def verify_macro_definitions(
    table: dict[str, Any],
    macro_tex: str,
    *,
    path_label: str = "macros.tex",
    extra_values: dict[str, str] | None = None,
) -> dict[str, Any]:
    """校验宏定义文件中的每个 \\newcommand 值与表重算值完全一致（字符串级）。"""
    expected = combine_macro_values(table, extra_values) if extra_values is not None else expected_macro_values(table)
    seen: dict[str, tuple[str, int]] = {}
    problems: list[str] = []

    for lineno, line in enumerate(macro_tex.splitlines(), start=1):
        m = DEF_MACRO_RE.search(line)
        if not m:
            continue
        name, val = m.group(1), m.group(2)
        if name in seen:
            prev_line = seen[name][1]
            problems.append(f"{path_label}:{lineno}: 宏 \\{name} 重复定义（首次在第 {prev_line} 行）")
        seen[name] = (val, lineno)

    for name, exp_val in expected.items():
        if name not in seen:
            problems.append(f"{path_label}: 缺少应有宏 \\{name}（表重算值={exp_val}）")
            continue
        got_val, lineno = seen[name]
        if got_val != exp_val:
            problems.append(
                f"{path_label}:{lineno}: 宏 \\{name} 定义值={got_val} 与表重算期望={exp_val} 不一致"
            )
    for name, (_val, lineno) in seen.items():
        if name not in expected:
            problems.append(f"{path_label}:{lineno}: 多余宏 \\{name} 在当前统计表中无对应单元格（疑似旧稿残留）")

    if problems:
        raise ValueError("论文数字宏定义不一致:\n  - " + "\n  - ".join(problems))
    return {"ok": True, "checked": len(expected)}


def verify_tex_macro_usage(
    tex_text: str,
    defined_names: Any,
    *,
    path_label: str = "main.tex",
    min_macros: int = 1,
    forbidden_patterns: tuple[str, ...] = (),
) -> dict[str, Any]:
    """校验正文 \\Bpz 宏引用均有效，且 BPZ_TABLE 标记块内不含手写小数。"""
    defined = set(defined_names)
    problems: list[str] = []
    used_count = 0
    in_block = False
    block_start_line = 0

    for lineno, raw_line in enumerate(tex_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped.startswith("%"):
            for pat in forbidden_patterns:
                if pat in raw_line:
                    problems.append(f"{path_label}:{lineno}: 出现旧稿禁用表述 {pat!r}（须改用真实结果与 \\Bpz 宏）")
        is_begin = stripped.startswith("% BPZ_TABLE_BEGIN")
        is_end = stripped.startswith("% BPZ_TABLE_END")
        if is_begin:
            if in_block:
                problems.append(f"{path_label}:{lineno}: BPZ_TABLE_BEGIN 嵌套未闭合（开始于 {block_start_line}）")
            in_block = True
            block_start_line = lineno
            continue
        if is_end:
            if not in_block:
                problems.append(f"{path_label}:{lineno}: BPZ_TABLE_END 无对应 BPZ_TABLE_BEGIN")
            in_block = False
            continue
        if stripped.startswith("%"):
            continue
        for m in USED_MACRO_RE.finditer(raw_line):
            used_count += 1
            if m.group(1) not in defined:
                problems.append(f"{path_label}:{lineno}: 正文引用了未定义宏 \\{m.group(1)}")
        if in_block:
            check_line = re.sub(r"\\Bpz[A-Za-z]+", "", raw_line)
            for dm in RAW_DECIMAL_RE.finditer(check_line):
                problems.append(
                    f"{path_label}:{lineno}: BPZ_TABLE 块内出现手写小数 '{dm.group(0)}'，必须改用 \\Bpz 宏（行片段: {stripped[:80]}）"
                )

    if in_block:
        problems.append(f"{path_label}: BPZ_TABLE_BEGIN（第 {block_start_line} 行）缺少对应 % BPZ_TABLE_END")
    if used_count < min_macros:
        problems.append(f"{path_label}: 正文使用 \\Bpz 宏数量 {used_count} 少于要求 {min_macros}（数字未接入单一来源）")

    if problems:
        raise ValueError("论文正文数字引用不一致:\n  - " + "\n  - ".join(problems))
    return {"ok": True, "used": used_count, "undefined": 0}


def _load_stats() -> Any:
    path = ROOT / "experiments" / "stats.py"
    spec = importlib.util.spec_from_file_location("_cpn_stats", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_paper_extra() -> Any:
    path = ROOT / "experiments" / "paper_extra.py"
    spec = importlib.util.spec_from_file_location("_cpn_paper_extra", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_checks(
    *,
    result_path: Path,
    table_path: Path,
    macros_path: Path,
    tex_paths: list[Path],
    min_macros: int = 1,
    skip_table_consistency: bool = False,
    extra_tables_path: Path | None = None,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    for p in [table_path, macros_path, *tex_paths]:
        if not p.exists():
            raise FileNotFoundError(f"文件不存在: {p}")
    if extra_tables_path is not None and not extra_tables_path.exists():
        raise FileNotFoundError(f"附加结果表不存在: {extra_tables_path}（请先运行 mise run exp:report）")
    table = json.loads(table_path.read_text(encoding="utf-8"))
    macros_text = macros_path.read_text(encoding="utf-8")

    consistency: dict[str, Any] = {"skipped": True}
    if not skip_table_consistency:
        if not result_path.exists():
            raise FileNotFoundError(f"结果 JSON 不存在: {result_path}")
        consistency = _load_stats().verify_consistency(result_path, table_path, strict=True)

    extra_values: dict[str, str] | None = None
    extra_report: dict[str, Any] = {"checked": False}
    if extra_tables_path is not None:
        pe = _load_paper_extra()
        stored_extra = json.loads(extra_tables_path.read_text(encoding="utf-8"))
        recomputed_extra = pe.build_extra_tables(results_dir if results_dir is not None else ROOT / "results")
        try:
            extra_report = pe.verify_extra_tables(stored_extra, recomputed_extra)
        except ValueError as exc:
            raise ValueError(f"附加结果表与原始结果重算不一致:\n{exc}") from exc
        extra_values = pe.expected_extra_macro_values(stored_extra)

    def_report = verify_macro_definitions(
        table, macros_text, path_label=str(macros_path), extra_values=extra_values
    )

    # 同步文件 paper/cas-dc/numbers.tex（若与 macros 不同路径且存在）必须与生成文件一致
    numbers_sync = macros_path.parent.parent.parent / "paper" / "cas-dc" / "numbers.tex"
    sync_checked = False
    if numbers_sync.exists() and numbers_sync.resolve() != macros_path.resolve():
        if numbers_sync.read_text(encoding="utf-8") != macros_text:
            raise ValueError(f"{numbers_sync} 与 {macros_path} 内容不同步，请重跑 mise run exp:report")
        sync_checked = True

    defined_names = [m.group(1) for m in DEF_MACRO_RE.finditer(macros_text)]
    tex_reports = []
    remaining_min = min_macros
    for tp in tex_paths:
        r = verify_tex_macro_usage(
            tp.read_text(encoding="utf-8"),
            defined_names,
            path_label=str(tp),
            min_macros=remaining_min if tp == tex_paths[-1] else 0,
            forbidden_patterns=DEFAULT_FORBIDDEN_TEX,
        )
        remaining_min = 0
        tex_reports.append({"tex": str(tp), **r})

    return {
        "ok": True,
        "table_consistency": consistency,
        "macro_definitions_checked": def_report["checked"],
        "numbers_sync_checked": sync_checked,
        "extra_table_consistency": extra_report,
        "tex": tex_reports,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="论文数字一致性校验（stats-004）")
    parser.add_argument("--result", default=str(ROOT / "results" / "e4_real.json"), help="统计结果 JSON")
    parser.add_argument("--table", default=str(ROOT / "results" / "tables" / "stats_table.json"), help="统计表 JSON")
    parser.add_argument("--macros", default=str(ROOT / "results" / "tables" / "e4_real_macros.tex"), help="宏定义 .tex")
    parser.add_argument("--tex", default=str(ROOT / "paper" / "cas-dc" / "main.tex"), help="论文主文件 .tex")
    parser.add_argument("--min-macros", type=int, default=10, help="正文至少使用的 \\Bpz 宏数量（默认 10）")
    parser.add_argument("--skip-table-consistency", action="store_true", help="跳过 table vs results JSON bootstrap 重算（调用方刚跑过 report.run 时使用）")
    parser.add_argument("--extra-tables", default=str(ROOT / "results" / "tables" / "paper_extra_tables.json"), help="附加结果表 JSON（paper-002）")
    parser.add_argument("--results-dir", default=str(ROOT / "results"), help="原始结果 JSON 目录（用于重算附加表）")
    parser.add_argument("--skip-extra", action="store_true", help="跳过附加结果表校验（仅调试用）")
    args = parser.parse_args(argv)
    try:
        report = run_checks(
            result_path=Path(args.result),
            table_path=Path(args.table),
            macros_path=Path(args.macros),
            tex_paths=[Path(args.tex)],
            min_macros=args.min_macros,
            skip_table_consistency=args.skip_table_consistency,
            extra_tables_path=None if args.skip_extra else Path(args.extra_tables),
            results_dir=Path(args.results_dir),
        )
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"论文数字一致性校验失败:\n{exc}", file=sys.stderr)
        return 1
    print(
        f"论文数字校验通过: 宏定义 {report['macro_definitions_checked']} 个，"
        f"正文宏引用 {sum(t['used'] for t in report['tex'])} 处，"
        f"table 重算一致性={'跳过(刚由 report.run 校验)' if report['table_consistency'].get('skipped') else '通过'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

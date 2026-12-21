"""报表与论文数字一致性校验（stats-004）。

论文正文用宏 ``\bpznumber{场景}{方法}{指标}{字段}{数值}`` 引用数字；本脚本从
``results/tables`` 的表逐格重算并比对，不一致时列出位置并以非零码退出。
论文数字只允许来自 results/tables（单一来源）。

用法：
    uv run python experiments/check_paper_numbers.py paper/cas-dc/main.tex results/tables/e4_real_stats.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

MACRO_RE = re.compile(
    r"\\bpznumber\{([^}]*)\}\{([^}]*)\}\{([^}]*)\}\{([^}]*)\}\{([^}]*)\}"
)


def extract_macros(tex: str) -> list[dict[str, Any]]:
    """从 LaTeX 源码提取所有 \bpznumber 宏。"""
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
    """逐宏比对表内数字；不一致抛 ValueError 并列出位置。"""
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="论文数字一致性校验（stats-004）")
    parser.add_argument("tex", help="论文 .tex 路径")
    parser.add_argument("table", help="results/tables 中的表 JSON 路径")
    args = parser.parse_args(argv)
    tex = Path(args.tex).read_text(encoding="utf-8")
    table = json.loads(Path(args.table).read_text(encoding="utf-8"))
    macros = extract_macros(tex)
    try:
        report = verify_macros(table, macros)
    except ValueError as exc:
        print(f"校验失败: {exc}")
        return 1
    if report["checked"] == 0:
        print("提示: 论文未使用 \\bpznumber 宏，数字单一来源未接入")
    else:
        print(f"论文数字校验通过: {report['checked']} 处与 {args.table} 一致")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

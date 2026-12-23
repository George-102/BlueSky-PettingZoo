"""stats-004：论文数字宏生成与全链路一致性校验测试。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def lm():
    return _load("_latex_macros_test", "experiments/latex_macros.py")


@pytest.fixture
def cpn():
    return _load("_cpn_test", "experiments/check_paper_numbers.py")


@pytest.fixture
def sample_table() -> dict:
    return {
        "rows": [
            {
                "scenario": "crossing",
                "method": "ippo",
                "metric": "task_completion_rate",
                "mean": 0.8416666,
                "std": 0.05,
                "ci_low": 0.75,
                "ci_high": 0.95,
                "n": 3,
            },
            {
                "scenario": "crossing",
                "method": "ippo",
                "metric": "episode_return",
                "mean": 99.59548,
                "std": 12.3,
                "ci_low": 80.0,
                "ci_high": 120.0,
                "n": 3,
            },
        ]
    }


def test_macro_naming_and_formatting(lm, sample_table) -> None:
    vals = lm.expected_macro_values(sample_table)
    assert vals["BpzCrossingIppoCompMean"] == "0.842"
    assert vals["BpzCrossingIppoCompCiLo"] == "0.750"
    assert vals["BpzCrossingIppoReturnMean"] == "99.60"
    assert vals["BpzCrossingIppoReturnN"] == "3"
    assert vals["BpzNTrainSeeds"] == "3"

    tex = lm.render_macros_tex(sample_table)
    assert r"\newcommand{\BpzCrossingIppoCompMean}{0.842}" in tex
    # 渲染可复现（两次调用完全一致）
    assert tex == lm.render_macros_tex(sample_table)


def test_verify_macro_definitions_roundtrip_and_tamper(lm, cpn, sample_table) -> None:
    tex = lm.render_macros_tex(sample_table)
    rep = cpn.verify_macro_definitions(sample_table, tex, path_label="numbers.tex")
    assert rep["ok"] is True and rep["checked"] == len(lm.expected_macro_values(sample_table))

    # 篡改某一宏的值 -> 报错并带行号与宏名
    lines = tex.splitlines()
    target_idx = next(i for i, ln in enumerate(lines) if "BpzCrossingIppoCompMean}" in ln)
    lines[target_idx] = r"\newcommand{\BpzCrossingIppoCompMean}{0.999}"
    bad = "\n".join(lines) + "\n"
    with pytest.raises(ValueError) as exc_info:
        cpn.verify_macro_definitions(sample_table, bad, path_label="numbers.tex")
    msg = str(exc_info.value)
    assert f"numbers.tex:{target_idx + 1}" in msg and "BpzCrossingIppoCompMean" in msg

    # 多余未在表中出现的旧宏 -> 报错
    with pytest.raises(ValueError, match="BpzOldLeftover"):
        cpn.verify_macro_definitions(sample_table, tex + r"\newcommand{\BpzOldLeftover}{1.00}" + "\n")

    # 重复定义同一宏 -> 报错
    dup = tex + r"\newcommand{\BpzCrossingIppoCompMean}{0.842}" + "\n"
    with pytest.raises(ValueError, match="重复定义"):
        cpn.verify_macro_definitions(sample_table, dup)


def test_verify_tex_macro_usage_undefined_and_block_decimals(cpn) -> None:
    defined = {"BpzCrossingIppoCompMean"}
    ok_tex = (
        "\\input{numbers.tex}\n"
        "crossing IPPO 完成率为 \\BpzCrossingIppoCompMean{}。\n"
        "% BPZ_TABLE_BEGIN\n"
        "crossing & ippo & \\BpzCrossingIppoCompMean{} \\\\\n"
        "% BPZ_TABLE_END\n"
    )
    res = cpn.verify_tex_macro_usage(ok_tex, defined, path_label="main.tex", min_macros=2)
    assert res["ok"] is True and res["used"] == 2

    with pytest.raises(ValueError, match="main.tex:1.*BpzNotDefined"):
        cpn.verify_tex_macro_usage("\\BpzNotDefined\n", defined, path_label="main.tex", min_macros=0)

    with pytest.raises(ValueError, match=r"main\.tex:2.*0\.99"):
        cpn.verify_tex_macro_usage(
            "% BPZ_TABLE_BEGIN\ncrossing & 0.99 \\\\\n% BPZ_TABLE_END\n",
            defined,
            path_label="main.tex",
            min_macros=0,
        )

    with pytest.raises(ValueError, match="BPZ_TABLE_BEGIN"):
        cpn.verify_tex_macro_usage(
            "% BPZ_TABLE_BEGIN\ncrossing & \\BpzCrossingIppoCompMean{} \\\\\n",
            defined,
            path_label="main.tex",
            min_macros=0,
        )

    with pytest.raises(ValueError, match="少于要求"):
        cpn.verify_tex_macro_usage("no macros here\n", defined, path_label="main.tex", min_macros=3)


def test_report_build_tables_writes_macro_file(tmp_path: Path) -> None:
    report = _load("_report_macros_test", "experiments/report.py")
    result = {
        "config": {"name": "x"},
        "protocol_sha256": "abc",
        "runs": [
            {"scenario": "crossing", "method": "ippo", "seed": s,
             "metrics": {"episode_return": {"mean": 10.0 + s, "std": 2.0}}}
            for s in range(3)
        ],
    }
    rp = tmp_path / "r.json"
    rp.write_text(json.dumps(result), encoding="utf-8")
    report.build_tables(rp, tmp_path / "tables")
    mf = tmp_path / "tables" / "e4_real_macros.tex"
    assert mf.exists() and "BpzCrossingIppoReturnMean" in mf.read_text(encoding="utf-8")


def test_mise_stats_verify_task_uses_checker_defaults() -> None:
    import re

    text = (ROOT / "mise.toml").read_text(encoding="utf-8")
    block = re.search(r'\[tasks\."stats:verify"\]\n(?:description = .*\n)?run = "([^"]+)"', text)
    assert block is not None
    run_cmd = block.group(1)
    assert "check_paper_numbers.py" in run_cmd and "e4_real_stats.json" not in run_cmd

"""图表脚本化与论文图表同步（stats-003）。TDD：先红后实现。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_report() -> object:
    path = ROOT / "experiments" / "report.py"
    spec = importlib.util.spec_from_file_location("_exp_report", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_report_has_generate_figures() -> None:
    m = _load_report()
    assert hasattr(m, "generate_figures")
    assert callable(m.generate_figures)


def test_report_has_build_tables() -> None:
    m = _load_report()
    assert hasattr(m, "build_tables")
    assert callable(m.build_tables)


def test_report_rejects_missing_result() -> None:
    m = _load_report()
    import pytest

    with pytest.raises(FileNotFoundError):
        m.run("results/__nonexistent__.json", tmp_out=None)  # type: ignore[attr-defined]


def test_build_tables_writes_json(tmp_path: Path) -> None:
    import json

    m = _load_report()
    result = {
        "config": {"name": "x"},
        "protocol_sha256": "abc",
        "runs": [
            {"scenario": "c", "method": "ippo", "seed": 0,
             "metrics": {"episode_return": {"mean": 10.0, "std": 2.0}}},
        ],
    }
    rp = tmp_path / "r.json"
    rp.write_text(json.dumps(result), encoding="utf-8")
    table = m.build_tables(rp, tmp_path / "tables")  # type: ignore[attr-defined]
    assert (tmp_path / "tables" / "stats_table.json").exists()
    assert table["rows"][0]["mean"] == 10.0


def test_mise_has_report_task() -> None:
    text = (ROOT / "mise.toml").read_text(encoding="utf-8")
    assert "exp:report" in text

"""报表与论文数字一致性校验（stats-004）。TDD：先红后实现。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_checker() -> object:
    path = ROOT / "experiments" / "check_paper_numbers.py"
    spec = importlib.util.spec_from_file_location("_check_paper", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_extract_number_macros() -> None:
    m = _load_checker()
    tex = r"""
    crossing & ippo & \bpznumber{crossing}{ippo}{episode_return}{mean}{12.34} \\
    \bpznumber{crossing}{ippo}{task_completion_rate}{mean}{0.85}
    """
    macros = m.extract_macros(tex)  # type: ignore[attr-defined]
    assert len(macros) == 2
    assert macros[0]["scenario"] == "crossing"
    assert macros[0]["method"] == "ippo"
    assert macros[0]["metric"] == "episode_return"
    assert macros[0]["field"] == "mean"
    assert macros[0]["value"] == 12.34


def test_verify_matches() -> None:
    m = _load_checker()
    table = {
        "rows": [
            {"scenario": "crossing", "method": "ippo", "metric": "episode_return",
             "mean": 12.34, "std": 1.5, "n": 3},
        ],
    }
    macros = [{
        "scenario": "crossing", "method": "ippo", "metric": "episode_return",
        "field": "mean", "value": 12.34, "raw": "x",
    }]
    report = m.verify_macros(table, macros)  # type: ignore[attr-defined]
    assert report["ok"] is True
    assert report["checked"] == 1


def test_verify_detects_mismatch() -> None:
    import pytest

    m = _load_checker()
    table = {
        "rows": [
            {"scenario": "crossing", "method": "ippo", "metric": "episode_return",
             "mean": 12.34, "std": 1.5, "n": 3},
        ],
    }
    macros = [{
        "scenario": "crossing", "method": "ippo", "metric": "episode_return",
        "field": "mean", "value": 99.0, "raw": "x",
    }]
    with pytest.raises(ValueError, match="不一致"):
        m.verify_macros(table, macros)  # type: ignore[attr-defined]


def test_no_macros_reports_zero() -> None:
    m = _load_checker()
    report = m.verify_macros({"rows": []}, [])  # type: ignore[attr-defined]
    assert report["ok"] is True
    assert report["checked"] == 0

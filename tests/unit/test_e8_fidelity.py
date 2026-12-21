"""E8-a/b 保真度对比函数（exp-008）。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_e8() -> object:
    path = ROOT / "experiments" / "e8_fidelity.py"
    spec = importlib.util.spec_from_file_location("_e8_fidelity", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _trace(offset: float = 0.0, *, reversed_term: bool = False) -> dict:
    return {
        "fingerprint": "fp",
        "trace": [{
            "aircraft": {"AC000": {
                "x": 1.0 + offset, "y": 2.0, "alt": 3.0, "gs": 4.0, "hdg": 5.0,
            }},
            "reward_terms": {"AC000": {"safety": 1.0, "progress": 2.0}},
            "terminations": {"AC000": reversed_term},
        }],
    }


def test_identical_traces_zero_error() -> None:
    m = _load_e8()
    r = m.compare_trajectories(_trace(), _trace())  # type: ignore[attr-defined]
    assert r["steps_compared"] == 1
    assert all(v["rmse"] == 0.0 for v in r["error"].values())
    assert r["termination_agreement"] == 1.0
    assert r["reward_term_correlation"]["safety"] == 1.0


def test_offset_traces_have_error() -> None:
    m = _load_e8()
    r = m.compare_trajectories(_trace(), _trace(2.0))  # type: ignore[attr-defined]
    assert r["error"]["x"]["rmse"] > 0
    assert r["error"]["y"]["rmse"] == 0


def test_termination_disagreement() -> None:
    m = _load_e8()
    r = m.compare_trajectories(_trace(), _trace(reversed_term=True))  # type: ignore[attr-defined]
    assert r["termination_agreement"] == 0.0


def test_fingerprint_mismatch_rejected() -> None:
    import pytest

    m = _load_e8()
    a = _trace()
    b = _trace()
    b["fingerprint"] = "other"
    with pytest.raises(ValueError, match="指纹"):
        m.compare_trajectories(a, b)  # type: ignore[attr-defined]

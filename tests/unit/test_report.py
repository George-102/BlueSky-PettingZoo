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


def test_report_aborts_before_tables_and_figures_on_invalid_protocol(tmp_path: Path, monkeypatch) -> None:
    """stats-002：结果/协议校验失败时，报表流程不得生成任何表或图。"""
    import json

    import pytest

    m = _load_report()
    # 协议只有一个 run（rule, seed0），但结果塞入不匹配的协议哈希 / 缺 run
    import yaml

    proto_data = {
        "name": "gate_test", "engine": "fake", "formal": False, "device": "cpu",
        "workers": 1, "out_root": str(tmp_path),
        "scenarios": [{"name": "crossing", "n_aircraft": 2}], "methods": ["rule"],
        "train_seeds": [0], "eval_seeds": [0], "train_seed_offset": 1000,
        "train_steps_by_scenario": {"crossing": 32}, "rollout_steps": 32,
        "trainer": {"hidden": [8, 8], "epochs": 1, "minibatch_size": 8, "lr": 0.001, "reward_scale": 0.02},
    }
    proto_path = tmp_path / "p.yaml"
    proto_path.write_text(yaml.safe_dump(proto_data), encoding="utf-8")
    from bluesky_pettingzoo.config.protocol import load_protocol

    proto = load_protocol(proto_path)
    bad_result = {"config": {"name": proto.name}, "protocol_sha256": "wrong", "runs": []}
    rp = tmp_path / "bad.json"
    rp.write_text(json.dumps(bad_result), encoding="utf-8")
    meta_path = tmp_path / "meta.json"
    meta_path.write_text("{}", encoding="utf-8")

    figures_dir = tmp_path / "figs"
    figures_dir.mkdir()
    marker = figures_dir / "should_not_exist.png"

    def fake_figs(*a, **k):
        marker.write_bytes(b"x")
        return [marker.name]

    monkeypatch.setattr(m, "generate_figures", fake_figs)
    out_dir = tmp_path / "tables"
    with pytest.raises(ValueError):
        m.run(rp, tmp_out=out_dir, protocol_path=proto_path, meta_path=meta_path, run_root=tmp_path)  # type: ignore[attr-defined]
    assert not marker.exists(), "校验失败时不得生成任何图"
    assert not out_dir.exists() or not list(out_dir.iterdir()), "校验失败时不得生成任何表"

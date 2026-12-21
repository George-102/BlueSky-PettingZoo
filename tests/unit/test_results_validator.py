"""结果完整性与协议一致性校验器（stats-002）。TDD：先红后实现。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from bluesky_pettingzoo.config.protocol import load_protocol
from bluesky_pettingzoo.experiment import runner

ROOT = Path(__file__).resolve().parents[2]


def _load_validator() -> object:
    path = ROOT / "experiments" / "check_results.py"
    spec = importlib.util.spec_from_file_location("_check_results", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _protocol_dict(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "name": "unit_validator",
        "engine": "fake",
        "formal": False,
        "device": "cpu",
        "workers": 1,
        "out_root": "results",
        "scenarios": [{"name": "crossing", "n_aircraft": 2}],
        "methods": ["rule", "ippo"],
        "train_seeds": [0],
        "eval_seeds": [10],
        "train_seed_offset": 1000,
        "train_steps_by_scenario": {"crossing": 32},
        "rollout_steps": 32,
        "trainer": {
            "hidden": [8, 8], "epochs": 1, "minibatch_size": 8,
            "lr": 0.001, "reward_scale": 0.02,
        },
    }
    data.update(overrides)
    return data


def _write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "proto.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _build_valid_result(tmp_path: Path) -> tuple[Path, Path, Path]:
    """构造协议 + 完整结果 + run_meta + run 目录（真实跑 2 个 fake run）。"""
    proto_path = _write(tmp_path, _protocol_dict())
    proto = load_protocol(proto_path)
    out = tmp_path / "result.json"
    meta = tmp_path / "meta.json"
    runner.run_protocol(
        proto, out_path=out, meta_path=meta, run_root=tmp_path,
        isolated=False, log=None,
    )
    return proto_path, out, meta


def test_valid_result_passes(tmp_path: Path) -> None:
    m = _load_validator()
    proto_path, out, meta = _build_valid_result(tmp_path)
    report = m.validate(proto_path, out, meta, tmp_path)  # type: ignore[attr-defined]
    assert report["ok"] is True
    assert report["run_count"] == 2
    assert report["problems"] == []


def test_missing_run_rejected(tmp_path: Path) -> None:
    m = _load_validator()
    proto_path, out, meta = _build_valid_result(tmp_path)
    # 删除一个 run 的 progress.json 使其缺失
    run_dir = tmp_path / "runs" / "unit_validator" / "crossing" / "ippo" / "seed0"
    (run_dir / "progress.json").unlink()
    with pytest.raises(ValueError, match="缺失|不完整"):
        m.validate(proto_path, out, meta, tmp_path)  # type: ignore[attr-defined]


def test_failed_run_rejected(tmp_path: Path) -> None:
    m = _load_validator()
    proto_path, out, meta = _build_valid_result(tmp_path)
    run_dir = tmp_path / "runs" / "unit_validator" / "crossing" / "ippo" / "seed0"
    prog = json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))
    prog["status"] = "failed"
    (run_dir / "progress.json").write_text(json.dumps(prog), encoding="utf-8")
    with pytest.raises(ValueError, match="failed"):
        m.validate(proto_path, out, meta, tmp_path)  # type: ignore[attr-defined]


def test_budget_mismatch_rejected(tmp_path: Path) -> None:
    m = _load_validator()
    proto_path, out, meta = _build_valid_result(tmp_path)
    run_dir = tmp_path / "runs" / "unit_validator" / "crossing" / "ippo" / "seed0"
    prog = json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))
    prog["done_steps"] = 16  # 协议预算 32
    (run_dir / "progress.json").write_text(json.dumps(prog), encoding="utf-8")
    with pytest.raises(ValueError, match="预算"):
        m.validate(proto_path, out, meta, tmp_path)  # type: ignore[attr-defined]


def test_protocol_hash_mismatch_rejected(tmp_path: Path) -> None:
    m = _load_validator()
    proto_path, out, meta = _build_valid_result(tmp_path)
    run_dir = tmp_path / "runs" / "unit_validator" / "crossing" / "ippo" / "seed0"
    prog = json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))
    prog["protocol_sha256"] = "0" * 64
    (run_dir / "progress.json").write_text(json.dumps(prog), encoding="utf-8")
    with pytest.raises(ValueError, match="协议哈希"):
        m.validate(proto_path, out, meta, tmp_path)  # type: ignore[attr-defined]


def test_result_json_run_keys_match_protocol(tmp_path: Path) -> None:
    m = _load_validator()
    proto_path, out, meta = _build_valid_result(tmp_path)
    payload = json.loads(out.read_text(encoding="utf-8"))
    payload["runs"] = payload["runs"][:1]  # 少一个 run
    out.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="不重不漏|run"):
        m.validate(proto_path, out, meta, tmp_path)  # type: ignore[attr-defined]


def test_missing_run_meta_rejected(tmp_path: Path) -> None:
    m = _load_validator()
    proto_path, out, _ = _build_valid_result(tmp_path)
    with pytest.raises(ValueError, match="run_meta"):
        m.validate(proto_path, out, tmp_path / "nope.json", tmp_path)  # type: ignore[attr-defined]

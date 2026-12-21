"""运行元数据与硬件指纹：协议哈希、种子、shard、硬件与汇总前校验（train-006）。"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from bluesky_pettingzoo.config.protocol import load_protocol
from bluesky_pettingzoo.core.types import RunMeta
from bluesky_pettingzoo.evaluation.run_meta import (
    REQUIRED_META_FIELDS,
    collect_protocol_meta,
    require_run_meta,
    validate_run_meta,
    write_run_meta,
)
from bluesky_pettingzoo.experiment import runner


def _protocol_dict(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "name": "unit_meta",
        "engine": "fake",
        "formal": False,
        "device": "cpu",
        "workers": 1,
        "out_root": "results",
        "scenarios": [{"name": "crossing", "n_aircraft": 2}],
        "methods": ["rule"],
        "train_seeds": [0],
        "eval_seeds": [10, 11],
        "train_seed_offset": 1000,
        "train_steps_by_scenario": {"crossing": 64},
        "rollout_steps": 32,
        "trainer": {
            "hidden": [8, 8],
            "epochs": 1,
            "minibatch_size": 16,
            "lr": 0.001,
            "reward_scale": 0.02,
        },
    }
    data.update(overrides)
    return data


def _write_protocol(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "proto.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _valid_meta(tmp_path: Path) -> tuple[Any, dict[str, Any], Path]:
    protocol = load_protocol(_write_protocol(tmp_path, _protocol_dict()))
    meta = collect_protocol_meta(protocol, device="cpu")
    path = tmp_path / "meta.json"
    write_run_meta(meta, path)
    return protocol, json.loads(path.read_text(encoding="utf-8")), path


# ---------------------------------------------------------------- 元数据内容


def test_protocol_meta_has_protocol_seeds_shard_hardware(tmp_path: Path) -> None:
    protocol, payload, _ = _valid_meta(tmp_path)
    proto = payload["protocol"]
    assert proto["name"] == "unit_meta"
    assert proto["file"] == "proto.yaml"
    assert proto["sha256"] == protocol.sha256()
    assert proto["engine"] == "fake"
    assert proto["formal"] is False

    seeds = payload["seeds"]
    assert seeds["train"] == [0]
    assert seeds["eval"] == [10, 11]
    assert seeds["train_seed_offset"] == 1000
    assert seeds["training_scenario_seeds"] == [1000, 1001]

    assert payload["shard"] == {"index": 0, "count": 1}

    hw = payload["hardware"]
    assert hw["device"] == "cpu"
    assert hw["cpu_count"] >= 1
    assert "torch" in hw and "cuda" in hw and "gpu" in hw
    assert payload["config_snapshot"]["extra"]["protocol_sha256"] == protocol.sha256()


def test_protocol_meta_hash_stable_and_distinct(tmp_path: Path) -> None:
    path = _write_protocol(tmp_path, _protocol_dict())
    m1 = collect_protocol_meta(load_protocol(path), device="cpu")
    m2 = collect_protocol_meta(load_protocol(path), device="cpu")
    assert m1.protocol is not None and m2.protocol is not None
    assert m1.protocol["sha256"] == m2.protocol["sha256"]

    other = load_protocol(_write_protocol(tmp_path, _protocol_dict(name="other")))
    m3 = collect_protocol_meta(other, device="cpu")
    assert m3.protocol is not None
    assert m3.protocol["sha256"] != m1.protocol["sha256"]


def test_shard_and_overrides_recorded(tmp_path: Path) -> None:
    protocol = load_protocol(_write_protocol(tmp_path, _protocol_dict()))
    meta = collect_protocol_meta(
        protocol, device="cpu", shard_index=2, shard_count=4, overrides={"max_runs": 3}
    )
    path = tmp_path / "m.json"
    write_run_meta(meta, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["shard"] == {"index": 2, "count": 4}
    assert payload["overrides"] == {"max_runs": 3}


def test_legacy_run_meta_backward_compatible(tmp_path: Path) -> None:
    path = tmp_path / "legacy.json"
    write_run_meta(
        RunMeta(config_snapshot={"a": 1}, engine_version="e", platform_version="p", git_commit="c"),
        path,
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload) == {"config_snapshot", "engine_version", "platform_version", "git_commit"}


# ---------------------------------------------------------------- 校验


def test_require_run_meta_accepts_valid(tmp_path: Path) -> None:
    _, payload, path = _valid_meta(tmp_path)
    assert require_run_meta(path) == payload
    assert validate_run_meta(payload) == []


def test_validate_detects_missing_top_level_fields(tmp_path: Path) -> None:
    _, payload, _ = _valid_meta(tmp_path)
    for key in REQUIRED_META_FIELDS:
        broken = copy.deepcopy(payload)
        del broken[key]
        problems = validate_run_meta(broken)
        assert any(key in p for p in problems), (key, problems)


def test_validate_detects_missing_sub_fields(tmp_path: Path) -> None:
    _, payload, _ = _valid_meta(tmp_path)
    cases = [
        (("protocol", "sha256"), "sha256"),
        (("protocol", "file"), "file"),
        (("seeds", "train"), "train"),
        (("seeds", "eval"), "eval"),
        (("hardware", "torch"), "torch"),
        (("hardware", "gpu"), "gpu"),
    ]
    for (section, field), needle in cases:
        broken = copy.deepcopy(payload)
        del broken[section][field]
        problems = validate_run_meta(broken)
        assert any(needle in p for p in problems), (section, field, problems)


def test_validate_rejects_bad_shard_and_non_object(tmp_path: Path) -> None:
    _, payload, _ = _valid_meta(tmp_path)
    broken = copy.deepcopy(payload)
    broken["shard"] = {"index": 3, "count": 2}
    assert any("shard" in p for p in validate_run_meta(broken))
    broken["shard"] = {"index": 0, "count": 0}
    assert any("shard" in p for p in validate_run_meta(broken))
    assert validate_run_meta(["not", "an", "object"]) != []


def test_require_run_meta_rejects_missing_file_and_truncated_json(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="run_meta"):
        require_run_meta(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="run_meta"):
        require_run_meta(bad)


def test_require_run_meta_rejects_incomplete_fields(tmp_path: Path) -> None:
    _, payload, _ = _valid_meta(tmp_path)
    del payload["hardware"]
    path = tmp_path / "incomplete.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="hardware"):
        require_run_meta(path)


def test_runner_refuses_summary_when_run_meta_incomplete(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    protocol = load_protocol(_write_protocol(tmp_path, _protocol_dict()))

    def _write_broken(meta: Any, path: Any) -> None:
        Path(path).write_text(json.dumps({"config_snapshot": {}}), encoding="utf-8")

    monkeypatch.setattr(runner, "write_run_meta", _write_broken)
    with pytest.raises(ValueError, match="run_meta"):
        runner.run_protocol(
            protocol,
            out_path=tmp_path / "r.json",
            meta_path=tmp_path / "m.json",
            isolated=False,
            log=lambda *a, **k: None,
        )

"""实验协议 YAML：加载、校验、哈希与 run 展开（train-001）。"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from bluesky_pettingzoo.config.protocol import (
    ALLOWED_DEVICES,
    ALLOWED_ENGINES,
    ALLOWED_METHODS,
    ProtocolError,
    RunSpec,
    load_protocol,
)

ROOT = Path(__file__).resolve().parents[2]
PROTO_DIR = ROOT / "experiments" / "protocols"


def _base() -> dict:
    return {
        "name": "unit",
        "engine": "bluesky",
        "formal": False,
        "device": "cpu",
        "workers": 1,
        "out_root": "results",
        "scenarios": [{"name": "crossing", "n_aircraft": 4}],
        "methods": ["ippo"],
        "train_seeds": [0],
        "eval_seeds": [10, 11],
        "train_seed_offset": 1000,
        "train_steps_by_scenario": {"crossing": 1024},
        "rollout_steps": 512,
        "trainer": {
            "hidden": [16, 16],
            "epochs": 2,
            "minibatch_size": 8,
            "lr": 0.001,
            "reward_scale": 0.02,
        },
    }


def _write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "proto.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _err(tmp_path: Path, data: dict) -> str:
    path = _write(tmp_path, data)
    with pytest.raises(ProtocolError) as exc:
        load_protocol(path)
    return str(exc.value)


# ---------------------------------------------------------------- 仓库内协议


def test_repo_protocols_load_and_expand() -> None:
    e4 = load_protocol(PROTO_DIR / "e4_real.yaml")
    assert e4.name == "e4_real"
    assert e4.engine == "bluesky"
    assert e4.formal is True
    assert e4.methods == ("random", "rule", "ippo", "mappo")
    assert e4.train_seeds == (0, 1, 2)
    assert e4.eval_seeds == tuple(range(10))
    assert e4.train_steps_by_scenario == {"crossing": 16384, "merging": 32768, "dense": 16384}
    assert e4.rollout_steps == 1024
    assert e4.trainer["hidden"] == [64, 64]
    assert e4.trainer["epochs"] == 10
    assert e4.trainer["minibatch_size"] == 64
    assert e4.trainer["lr"] == pytest.approx(2e-3)
    assert e4.trainer["reward_scale"] == pytest.approx(0.02)
    runs = e4.expand_runs()
    assert len(runs) == 3 * 4 * 3
    assert len({r.key() for r in runs}) == len(runs)

    tier_a = load_protocol(PROTO_DIR / "tier_a.yaml")
    assert tier_a.name == "tier_a"
    assert tier_a.engine == "bluesky"
    assert tier_a.formal is True
    runs_a = tier_a.expand_runs()
    assert len(runs_a) == 1 * 2 * 2
    assert {r.train_steps for r in runs_a} == {8192}


def test_repo_protocol_hashes_are_stable_and_distinct() -> None:
    first = load_protocol(PROTO_DIR / "e4_real.yaml").sha256()
    second = load_protocol(PROTO_DIR / "e4_real.yaml").sha256()
    assert first == second
    assert len(first) == 64
    assert first != load_protocol(PROTO_DIR / "tier_a.yaml").sha256()


def test_hash_ignores_formatting_but_tracks_content(tmp_path: Path) -> None:
    data = _base()
    h1 = load_protocol(_write(tmp_path, data)).sha256()
    text = (tmp_path / "proto.yaml").read_text(encoding="utf-8")
    (tmp_path / "proto.yaml").write_text("# comment\n" + text, encoding="utf-8")
    assert load_protocol(tmp_path / "proto.yaml").sha256() == h1
    data["trainer"]["lr"] = 0.5
    assert load_protocol(_write(tmp_path, data)).sha256() != h1


def test_expand_runs_fields_and_paths(tmp_path: Path) -> None:
    data = _base()
    data["scenarios"] = [{"name": "crossing", "n_aircraft": 4}, {"name": "dense", "n_aircraft": 10}]
    data["methods"] = ["ippo", "mappo"]
    data["train_seeds"] = [0, 1]
    data["train_steps_by_scenario"] = {"crossing": 1024, "dense": 2048}
    proto = load_protocol(_write(tmp_path, data))
    runs = proto.expand_runs()
    assert len(runs) == 2 * 2 * 2
    run = runs[0]
    assert isinstance(run, RunSpec)
    assert run.key() == "unit/crossing/ippo/seed0"
    assert run.train_steps == 1024
    assert run.run_dir(tmp_path) == tmp_path / "runs" / "unit" / "crossing" / "ippo" / "seed0"
    dense = [r for r in runs if r.scenario == "dense"][0]
    assert dense.train_steps == 2048
    assert all(r.device == "cpu" and r.workers == 1 for r in runs)


def test_training_scenario_seeds_are_disjoint_from_eval_seeds() -> None:
    proto = load_protocol(PROTO_DIR / "e4_real.yaml")
    generated = proto.training_scenario_seeds()
    assert generated.isdisjoint(set(proto.eval_seeds))
    assert min(generated) == 1000


# ---------------------------------------------------------------- 拒绝用例


def test_missing_required_fields_rejected(tmp_path: Path) -> None:
    required = [
        "name",
        "engine",
        "scenarios",
        "methods",
        "train_seeds",
        "eval_seeds",
        "train_steps_by_scenario",
        "rollout_steps",
        "trainer",
        "device",
        "workers",
        "out_root",
    ]
    for key in required:
        data = _base()
        del data[key]
        msg = _err(tmp_path, data)
        assert key in msg, (key, msg)


def test_unknown_fields_rejected(tmp_path: Path) -> None:
    data = _base()
    data["methodz"] = ["ippo"]
    msg = _err(tmp_path, data)
    assert "methodz" in msg


def test_unknown_trainer_field_rejected(tmp_path: Path) -> None:
    data = _base()
    data["trainer"]["clip_eps"] = 0.2
    msg = _err(tmp_path, data)
    assert "clip_eps" in msg


def test_illegal_engine_rejected(tmp_path: Path) -> None:
    data = _base()
    data["engine"] = "gazebo"
    msg = _err(tmp_path, data)
    assert "engine" in msg
    assert set(ALLOWED_ENGINES) == {"bluesky", "fake"}


def test_non_positive_budget_or_hyperparam_rejected(tmp_path: Path) -> None:
    cases = [
        (lambda d: d["train_steps_by_scenario"].__setitem__("crossing", 0), "crossing"),
        (lambda d: d.__setitem__("rollout_steps", 0), "rollout_steps"),
        (lambda d: d["trainer"].__setitem__("lr", 0.0), "lr"),
        (lambda d: d["trainer"].__setitem__("epochs", -1), "epochs"),
        (lambda d: d["trainer"].__setitem__("minibatch_size", 0), "minibatch_size"),
        (lambda d: d["trainer"].__setitem__("reward_scale", -0.1), "reward_scale"),
        (lambda d: d["trainer"].__setitem__("hidden", []), "hidden"),
        (lambda d: d.__setitem__("workers", 0), "workers"),
    ]
    for mutate, needle in cases:
        data = _base()
        mutate(data)
        msg = _err(tmp_path, data)
        assert needle in msg, (needle, msg)


def test_n_aircraft_exceeding_pool_capacity_rejected(tmp_path: Path) -> None:
    data = _base()
    data["scenarios"] = [{"name": "dense", "n_aircraft": 101}]
    data["train_steps_by_scenario"] = {"dense": 1024}
    msg = _err(tmp_path, data)
    assert "id_pool_capacity" in msg


def test_training_scenario_seed_overlap_rejected(tmp_path: Path) -> None:
    data = _base()
    data["train_seed_offset"] = 0
    data["train_seeds"] = [0]
    data["eval_seeds"] = [0, 11]
    msg = _err(tmp_path, data)
    assert "seed" in msg.lower()

    data = _base()
    data["eval_seeds"] = [10, 1000]
    msg = _err(tmp_path, data)
    assert "seed" in msg.lower()


def test_duplicate_scenarios_or_seeds_rejected(tmp_path: Path) -> None:
    data = _base()
    data["scenarios"] = [{"name": "crossing", "n_aircraft": 4}, {"name": "crossing", "n_aircraft": 4}]
    assert "重复" in _err(tmp_path, data)

    data = _base()
    data["train_seeds"] = [0, 0]
    assert "重复" in _err(tmp_path, data)


def test_unknown_method_and_bad_device_rejected(tmp_path: Path) -> None:
    data = _base()
    data["methods"] = ["ppo"]
    msg = _err(tmp_path, data)
    assert "ppo" in msg
    assert "ippo" in ALLOWED_METHODS

    data = _base()
    data["device"] = "tpu"
    msg = _err(tmp_path, data)
    assert "device" in msg
    assert set(ALLOWED_DEVICES) == {"cpu", "cuda"}


def test_missing_scenario_budget_rejected(tmp_path: Path) -> None:
    data = _base()
    data["train_steps_by_scenario"] = {"merging": 1024}
    msg = _err(tmp_path, data)
    assert "crossing" in msg


def test_fake_engine_cannot_be_formal(tmp_path: Path) -> None:
    data = _base()
    data["engine"] = "fake"
    data["formal"] = True
    msg = _err(tmp_path, data)
    assert "formal" in msg and "fake" in msg

    data = _base()
    data["engine"] = "fake"
    data["formal"] = False
    proto = load_protocol(_write(tmp_path, data))
    assert proto.formal is False


def test_protocol_error_is_value_error() -> None:
    assert issubclass(ProtocolError, ValueError)

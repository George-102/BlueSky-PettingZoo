"""可选几何扰动强度 jitter_scale（exp-007）：默认 1.0 必须与既有场景逐位一致。"""
from __future__ import annotations

import pytest

from bluesky_pettingzoo.config.config import ConfigSchema
from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.scenarios.builtin import DenseScenario


def test_jitter_scale_default_and_one_are_identical() -> None:
    gen = DenseScenario()
    spec = gen.default_spec(7, n_aircraft=6)
    inst_default = gen.generate(spec)
    inst_one = gen.generate(spec, jitter_scale=1.0)
    assert inst_default.fingerprint == inst_one.fingerprint
    assert inst_default.flights == inst_one.flights


def test_jitter_scale_amplifies_declared_perturbations() -> None:
    gen = DenseScenario()
    spec = gen.default_spec(3, n_aircraft=8)
    base = gen.generate(spec, jitter_scale=1.0)
    wide = gen.generate(spec, jitter_scale=3.0)
    assert base.fingerprint != wide.fingerprint
    # 所有非零进入时刻的偏移量上界不超过 scale * 0.4 + dt 舍入余量
    for fb, fw in zip(base.flights, wide.flights, strict=True):
        if fb.entry_time > 0:
            assert abs(fw.entry_time - fb.entry_time) <= 2 * 0.4 + 0.2 + 1e-9


def test_parallel_env_passes_jitter_scale_and_default_fingerprint_stable() -> None:
    cfg_default = {"scenario": {"name": "dense", "n_aircraft": 4, "seed": 11}}
    cfg_wide = {"scenario": {"name": "dense", "n_aircraft": 4, "seed": 11, "jitter_scale": 3.0}}
    e0 = BlueSkyParallelEnv(engine="fake", config=cfg_default)
    e1 = BlueSkyParallelEnv(engine="fake", config=cfg_default | {"scenario": {**cfg_default["scenario"], "jitter_scale": 1.0}})
    e3 = BlueSkyParallelEnv(engine="fake", config=cfg_wide)
    try:
        e0.reset(seed=11)
        e1.reset(seed=11)
        e3.reset(seed=11)
        assert e0.scenario_fingerprint == e1.scenario_fingerprint
        assert e0.scenario_fingerprint != e3.scenario_fingerprint
    finally:
        e0.close()
        e1.close()
        e3.close()


def test_negative_jitter_scale_rejected() -> None:
    cfg = {"scenario": {"name": "dense", "n_aircraft": 4, "jitter_scale": -0.5}}
    with pytest.raises(ValueError):
        ConfigSchema.validate(cfg)

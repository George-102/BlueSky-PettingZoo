"""场景生成、指纹、YAML 与校验测试。"""
from __future__ import annotations

import pytest

from bluesky_pettingzoo.config.config import EnvConfig
from bluesky_pettingzoo.scenarios.registry import ScenarioRegistry
from bluesky_pettingzoo.scenarios.spec import ScenarioSpec


@pytest.fixture()
def registry() -> ScenarioRegistry:
    return ScenarioRegistry(EnvConfig.from_dict())


def test_registry_lists_three_scenarios(registry: ScenarioRegistry) -> None:
    assert registry.list_scenarios() == ["crossing", "dense", "merging"]


def test_same_seed_is_deterministic(registry: ScenarioRegistry) -> None:
    a = registry.build("crossing", 42, n_aircraft=4)
    b = registry.build("crossing", 42, n_aircraft=4)
    assert a.fingerprint == b.fingerprint
    assert [f.to_dict() for f in a.flights] == [f.to_dict() for f in b.flights]
    c = registry.build("crossing", 43, n_aircraft=4)
    assert a.fingerprint != c.fingerprint


def test_fingerprint_changes_with_generated_flights(registry: ScenarioRegistry) -> None:
    inst = registry.build("crossing", 1, n_aircraft=4)
    gen = registry._generators["crossing"]
    fp2 = gen.fingerprint(inst.spec, inst.flights)
    assert fp2 == inst.fingerprint
    flights = [f.to_dict() for f in inst.flights]
    flights[0]["cruise_speed"] += 1.0
    from bluesky_pettingzoo.scenarios.spec import FlightPlanSpec

    modified = [FlightPlanSpec.from_dict(f) for f in flights]
    assert gen.fingerprint(inst.spec, modified) != inst.fingerprint


def test_yaml_roundtrip(tmp_path, registry: ScenarioRegistry) -> None:
    inst = registry.build("merging", 3, n_aircraft=4)
    path = tmp_path / "scenario.yaml"
    inst.spec.to_yaml(path)
    loaded = ScenarioSpec.from_yaml(path)
    assert loaded.to_dict() == inst.spec.to_dict()


def test_scenario_validation_rejects_bad_config(registry: ScenarioRegistry) -> None:
    gen = registry._generators["crossing"]
    spec = gen.default_spec(0, n_aircraft=2)
    for f in spec.flights:
        f.entry_time = 5.0
    with pytest.raises(ValueError):
        gen.validate(spec, spec.flights)
    spec2 = gen.default_spec(0, n_aircraft=2)
    spec2.n_aircraft = 3
    with pytest.raises(ValueError):
        gen.validate(spec2, spec2.flights)


def test_dense_scenario_has_dynamic_entries(registry: ScenarioRegistry) -> None:
    inst = registry.build("dense", 7, n_aircraft=10)
    entries = [f.entry_time for f in inst.flights]
    assert entries[0] == 0.0
    assert len(set(entries)) > 1
    assert all(e >= 0 for e in entries)


def test_all_builtin_scenarios_validate(registry: ScenarioRegistry) -> None:
    for name in registry.list_scenarios():
        for seed in range(3):
            inst = registry.build(name, seed, n_aircraft=4 if name != "dense" else 10)
            assert inst.fingerprint

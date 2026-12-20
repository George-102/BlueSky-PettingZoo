"""PettingZoo Parallel API 合规测试：严格模式 + 槽位模式。"""
from __future__ import annotations

import warnings

from pettingzoo.test import parallel_api_test

from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv


def _strict_env() -> BlueSkyParallelEnv:
    return BlueSkyParallelEnv(
        engine="fake",
        config={
            "scenario": {"name": "crossing", "n_aircraft": 4, "seed": 0},
            "termination": {"los_tolerance": 100.0},
        },
    )


def test_parallel_api_compliance_strict() -> None:
    env = _strict_env()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        parallel_api_test(env, num_cycles=120)
    msgs = [str(w.message) for w in caught if "Live agent" in str(w.message) or "No agents" in str(w.message)]
    assert msgs == []


def test_parallel_api_compliance_slot_mode() -> None:
    from bluesky_pettingzoo.wrappers.slot_mode import SlotModeWrapper

    env = SlotModeWrapper(_strict_env())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        parallel_api_test(env, num_cycles=120)
    msgs = [str(w.message) for w in caught if "Live agent" in str(w.message) or "No agents" in str(w.message)]
    assert msgs == []

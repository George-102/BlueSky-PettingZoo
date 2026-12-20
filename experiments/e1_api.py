"""E1：API 合规与功能验证（严格模式 + 槽位模式 + AEC 互转冒烟）。

运行：`uv run python experiments/e1_api.py`
产出：results/e1_compliance.json
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

from pettingzoo.test import parallel_api_test

from bluesky_pettingzoo.core.parallel_env import BlueSkyParallelEnv
from bluesky_pettingzoo.wrappers.slot_mode import SlotModeWrapper

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "e1_compliance.json"


def _env() -> BlueSkyParallelEnv:
    return BlueSkyParallelEnv(
        engine="fake",
        config={
            "scenario": {"name": "crossing", "n_aircraft": 4, "seed": 0},
            "termination": {"los_tolerance": 100.0},
        },
    )


def main() -> dict:
    results: dict = {"strict": {}, "slot": {}, "aec_conversion": {}}
    for key, env in (("strict", _env()), ("slot", SlotModeWrapper(_env()))):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            parallel_api_test(env, num_cycles=120)
        relevant = [
            str(w.message)
            for w in caught
            if "Live agent" in str(w.message) or "No agents" in str(w.message)
        ]
        results[key] = {"passed": True, "warnings": relevant, "num_cycles": 120}
        env.close()

    # AEC 包装器互转冒烟
    from pettingzoo.utils.conversions import parallel_to_aec_wrapper

    env = _env()
    aec = parallel_to_aec_wrapper(env)
    aec.reset(seed=0)
    assert aec.agents
    obs, rew, term, trunc, info = aec.last()
    action = aec.action_space(aec.agent_selection).sample()
    aec.step(action)
    results["aec_conversion"] = {"passed": True, "agents": len(env.possible_agents)}
    env.close()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


if __name__ == "__main__":
    main()

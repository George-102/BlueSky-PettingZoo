"""Tier B checkpoint 的确定性运行 → Replayer 重放抽查。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml

from bluesky_pettingzoo.config.protocol import load_protocol
from bluesky_pettingzoo.experiment import runner

ROOT = Path(__file__).resolve().parents[2]


def _load_script() -> object:
    path = ROOT / "scripts" / "check_tier_b_replay.py"
    spec = importlib.util.spec_from_file_location("_check_tier_b_replay", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_checkpoint_replay_matches_direct_fake_run(tmp_path: Path) -> None:
    protocol_path = tmp_path / "proto.yaml"
    protocol_path.write_text(
        yaml.safe_dump(
            {
                "name": "unit_replay",
                "engine": "fake",
                "formal": False,
                "device": "cpu",
                "workers": 1,
                "out_root": "results",
                "scenarios": [{"name": "crossing", "n_aircraft": 2}],
                "methods": ["ippo"],
                "train_seeds": [0],
                "eval_seeds": [10],
                "train_seed_offset": 1000,
                "train_steps_by_scenario": {"crossing": 96},
                "rollout_steps": 32,
                "trainer": {
                    "hidden": [8, 8],
                    "epochs": 1,
                    "minibatch_size": 8,
                    "lr": 0.001,
                    "reward_scale": 0.02,
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    protocol = load_protocol(protocol_path)
    run_spec = protocol.expand_runs()[0]
    run_dir = tmp_path / "run"
    runner.execute_run(protocol, run_spec, run_dir=run_dir, log=None)

    module = _load_script()
    result = module.check_run(protocol, run_spec, run_dir, eval_seed=10)  # type: ignore[attr-defined]

    assert result["deterministic"] is True
    assert result["steps"] > 0
    assert result["replay_max_abs_diff_xy"] == 0.0
    assert result["replay_sim_time_abs_diff"] == 0.0
    assert result["replay_return_abs_diff"] <= 1e-9

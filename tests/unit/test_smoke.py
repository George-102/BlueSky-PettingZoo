"""端到端冒烟：协议、脚本、mise 任务与 CI 声明（train-007）。"""
from __future__ import annotations

import importlib.util
import json
import tomllib
from pathlib import Path
from typing import Any

from bluesky_pettingzoo.config.protocol import load_protocol
from bluesky_pettingzoo.evaluation.run_meta import require_run_meta
from bluesky_pettingzoo.experiment.run_store import RUN_FILES, ProgressRecord

ROOT = Path(__file__).resolve().parents[2]
SMOKE_PROTOCOL = ROOT / "experiments" / "protocols" / "smoke.yaml"


def _load_script(name: str) -> Any:
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_smoke_protocol_is_small_fake_and_isolated() -> None:
    protocol = load_protocol(SMOKE_PROTOCOL)
    assert protocol.name == "smoke"
    assert protocol.engine == "fake"
    assert protocol.formal is False
    assert protocol.out_root != "results"
    assert protocol.out_root.startswith("results/")
    assert protocol.methods == ("rule", "ippo")
    assert protocol.train_steps_by_scenario["crossing"] <= 128
    assert protocol.rollout_steps < protocol.train_steps_by_scenario["crossing"]
    assert len(protocol.expand_runs()) == 2


def test_smoke_script_end_to_end(tmp_path: Path) -> None:
    module = _load_script("run_smoke")
    work = tmp_path / "smoke"
    assert module.main(["--work-dir", str(work), "--in-process"]) == 0

    assert (work / "smoke.json").exists()
    meta = require_run_meta(work / "smoke_run_meta.json")
    assert meta["protocol"]["name"] == "smoke"

    payload = json.loads((work / "smoke.json").read_text(encoding="utf-8"))
    assert len(payload["runs"]) == 2
    for method in ("rule", "ippo"):
        run_dir = work / "runs" / "smoke" / "crossing" / method / "seed0"
        for name in RUN_FILES:
            assert (run_dir / name).exists(), f"{method}:{name}"
        prog = ProgressRecord.load(run_dir / "progress.json")
        assert prog is not None and prog.status == "done" and prog.attempts == 1

    resumed_dir = work / "resume" / "runs" / "smoke" / "crossing" / "ippo" / "seed0"
    resumed_prog = ProgressRecord.load(resumed_dir / "progress.json")
    assert resumed_prog is not None
    assert resumed_prog.status == "done"
    assert resumed_prog.attempts == 2
    assert resumed_prog.done_steps == 64
    resumed_payload = json.loads((work / "resume" / "smoke.json").read_text(encoding="utf-8"))
    full_ippo = next(r for r in payload["runs"] if r["method"] == "ippo")
    resumed_ippo = resumed_payload["runs"][0]
    assert full_ippo["metrics"]["episode_return"] == resumed_ippo["metrics"]["episode_return"]
    assert len(resumed_ippo["training_history"]) == 2


def test_smoke_mise_task_and_ci_wired() -> None:
    data = tomllib.loads((ROOT / "mise.toml").read_text(encoding="utf-8"))
    tasks = data["tasks"]
    assert "exp:smoke" in tasks
    assert "run_smoke.py" in tasks["exp:smoke"]["run"]
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "run_smoke.py" in ci
    assert "extra train" in ci

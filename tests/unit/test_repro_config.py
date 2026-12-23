"""CPU-only 复现环境的配置契约。"""

from __future__ import annotations

import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_init_dry_run_installs_before_verify() -> None:
    if shutil.which("mise") is None:
        pytest.skip("mise is not installed")

    result = subprocess.run(
        ["mise", "run", "--dry-run", "init"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    output = result.stdout + result.stderr

    assert result.returncode == 0, output
    lines = output.splitlines()
    install_at = next(index for index, line in enumerate(lines) if line.startswith("[install] $"))
    verify_call_at = next(
        index for index, line in enumerate(lines) if line.startswith("[init] $ mise run verify")
    )
    assert install_at < verify_call_at, output
    assert not any(line.startswith("[verify] $") for line in lines), output


def test_real_engine_mise_task_is_cpu_resumable() -> None:
    data = tomllib.loads((ROOT / "mise.toml").read_text(encoding="utf-8"))
    task = data["tasks"]["exp:real"]
    command = task["run"]
    assert "run_protocol.py" in command
    assert "experiments/protocols/e4_real.yaml" in command
    assert "--resume" in command
    assert "--device cpu" in command


def test_tier_b_replay_mise_task_is_wired() -> None:
    data = tomllib.loads((ROOT / "mise.toml").read_text(encoding="utf-8"))
    command = data["tasks"]["exp:replay"]["run"]
    assert "check_tier_b_replay.py" in command
    assert "experiments/protocols/e4_real.yaml" in command


def test_e7_mise_tasks_use_isolated_policy_root() -> None:
    data = tomllib.loads((ROOT / "mise.toml").read_text(encoding="utf-8"))
    train = data["tasks"]["exp:e7:policies"]["run"]
    scan = data["tasks"]["exp:e7"]["run"]
    assert "--train-seeds 0" in train
    assert "--run-root results/e7_policies" in train
    assert "--run-root results/e7_policies" in scan


def test_torch_lock_is_cpu_only() -> None:
    with (ROOT / "uv.lock").open("rb") as handle:
        lock = tomllib.load(handle)

    torch = next(package for package in lock["package"] if package["name"] == "torch")
    registry = torch["source"]["registry"]
    assert registry == "https://download.pytorch.org/whl/cpu", torch["source"]
    assert not any(package["name"].startswith("nvidia-") for package in lock["package"])

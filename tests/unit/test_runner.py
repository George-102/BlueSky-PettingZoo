"""实验编排：协议驱动的训练/评估入口与设备贯通（train-002）。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from bluesky_pettingzoo.config.protocol import load_protocol
from bluesky_pettingzoo.evaluation.run_meta import hardware_info
from bluesky_pettingzoo.experiment import runner

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str) -> Any:
    path = ROOT / "experiments" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_exp_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _protocol_dict(**overrides: Any) -> dict:
    data: dict[str, Any] = {
        "name": "unit_runner",
        "engine": "fake",
        "formal": False,
        "device": "cpu",
        "workers": 1,
        "out_root": "results",
        "scenarios": [{"name": "crossing", "n_aircraft": 2}],
        "methods": ["ippo"],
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


def _write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "proto.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------- run_one


def test_run_one_ippo_trains_and_evaluates(tmp_path: Path) -> None:
    protocol = load_protocol(_write(tmp_path, _protocol_dict()))
    spec = protocol.expand_runs()[0]
    result = runner.run_one(protocol, spec)
    assert result["scenario"] == "crossing"
    assert result["method"] == "ippo"
    assert result["seed"] == 0
    assert result["device"] == "cpu"
    assert len(result["training_history"]) == 2  # 64 / 32
    for key in ("collision_count", "task_completion_rate", "episode_return"):
        assert "mean" in result["metrics"][key] and "std" in result["metrics"][key]
    assert result["wall_time"] > 0


def test_run_one_baselines_skip_training(tmp_path: Path) -> None:
    for method in ("random", "rule"):
        data = _protocol_dict(methods=[method])
        protocol = load_protocol(_write(tmp_path, data))
        result = runner.run_one(protocol, protocol.expand_runs()[0])
        assert result["method"] == method
        assert result["training_history"] == []
        assert "task_completion_rate" in result["metrics"]


def test_run_one_passes_device_and_trainer_kwargs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    class _SpyTrainer:
        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)

        def evaluate(self, env: Any = None, seeds: Any = None, engine: str = "fake") -> dict:
            return {
                "aggregate": {"episode_return": {"mean": 1.0, "std": 0.0}},
                "records": [],
            }

    monkeypatch.setattr(runner, "IPPOTrainer", _SpyTrainer)
    monkeypatch.setattr(runner, "run_training", lambda trainer, **kw: {"history": [{"total_loss": 0.5}]})
    monkeypatch.setattr(runner, "load_checkpoint", lambda trainer, path: {})
    protocol = load_protocol(_write(tmp_path, _protocol_dict()))
    spec = protocol.expand_runs()[0]
    result = runner.run_one(protocol, spec, device="cpu")
    assert seen["device"] == "cpu"
    assert seen["hidden"] == [8, 8]
    assert seen["epochs"] == 1
    assert seen["minibatch_size"] == 16
    assert seen["lr"] == pytest.approx(0.001)
    assert seen["reward_scale"] == pytest.approx(0.02)
    assert seen["seed"] == 0
    assert result["training_history"] == [{"total_loss": 0.5}]


def test_run_one_unknown_method_rejected(tmp_path: Path) -> None:
    protocol = load_protocol(_write(tmp_path, _protocol_dict()))
    spec = protocol.expand_runs()[0]
    bad = spec.__class__(**{**spec.__dict__, "method": "magic"})
    with pytest.raises(ValueError, match="magic"):
        runner.run_one(protocol, bad)


# ---------------------------------------------------------------- run_protocol


def test_run_protocol_writes_results_and_run_meta(tmp_path: Path) -> None:
    data = _protocol_dict(methods=["rule", "random"])
    protocol = load_protocol(_write(tmp_path, data))
    out = tmp_path / "out" / "unit_runner.json"
    meta = tmp_path / "out" / "unit_runner_run_meta.json"
    payload = runner.run_protocol(
        protocol, out_path=out, meta_path=meta, isolated=False, log=lambda *a, **k: None
    )

    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["config"]["name"] == "unit_runner"
    assert saved["protocol_sha256"] == protocol.sha256()
    assert len(saved["runs"]) == 2
    assert payload["runs"][0]["method"] == "rule"

    meta_saved = json.loads(meta.read_text(encoding="utf-8"))
    assert meta_saved["git_commit"]
    assert meta_saved["engine_version"].startswith("bluesky-simulator==")
    extra = meta_saved["config_snapshot"]["extra"]
    assert extra["protocol_sha256"] == protocol.sha256()
    hw = extra["hardware"]
    assert hw["device"] == "cpu"
    assert hw["cpu_count"] >= 1
    assert "torch" in hw and "cuda" in hw and "gpu" in hw


def test_run_protocol_filters_and_max_runs(tmp_path: Path) -> None:
    data = _protocol_dict(methods=["rule", "random"])
    protocol = load_protocol(_write(tmp_path, data))
    out = tmp_path / "r.json"
    payload = runner.run_protocol(
        protocol, methods=["rule"], max_runs=1, out_path=out, meta_path=tmp_path / "m.json",
        isolated=False, log=lambda *a, **k: None,
    )
    assert [r["method"] for r in payload["runs"]] == ["rule"]


def test_run_protocol_device_override(tmp_path: Path) -> None:
    protocol = load_protocol(_write(tmp_path, _protocol_dict(methods=["rule"])))
    out = tmp_path / "r.json"
    meta = tmp_path / "m.json"
    payload = runner.run_protocol(
        protocol, device="cpu", out_path=out, meta_path=meta, isolated=False,
        log=lambda *a, **k: None,
    )
    assert payload["runs"][0]["device"] == "cpu"
    saved = json.loads(meta.read_text(encoding="utf-8"))
    assert saved["config_snapshot"]["extra"]["hardware"]["device"] == "cpu"


def test_cuda_device_rejected_when_unavailable(tmp_path: Path) -> None:
    import torch

    if torch.cuda.is_available():
        pytest.skip("CUDA 可用，跳过不可用分支")
    protocol = load_protocol(_write(tmp_path, _protocol_dict(methods=["rule"])))
    with pytest.raises(RuntimeError, match="cuda"):
        runner.run_protocol(protocol, device="cuda", out_path=tmp_path / "r.json", log=lambda *a, **k: None)


def test_hardware_info_reports_device() -> None:
    info = hardware_info("cpu")
    assert info["device"] == "cpu"
    assert info["cpu_count"] >= 1
    assert "torch" in info and "cuda" in info and "gpu" in info


# ---------------------------------------------------------------- CLI


def test_cli_run_protocol(tmp_path: Path) -> None:
    module = _load_script("run_protocol")
    data = _protocol_dict(methods=["rule"])
    proto_path = _write(tmp_path, data)
    out = tmp_path / "cli_out.json"
    module.main([str(proto_path), "--device", "cpu", "--out", str(out)])
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["config"]["name"] == "unit_runner"
    assert len(saved["runs"]) == 1
    assert (tmp_path / "unit_runner_run_meta.json").exists()


def test_cli_filters_train_seeds_and_run_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    module = _load_script("run_protocol")
    proto_path = _write(tmp_path, _protocol_dict(methods=["rule"], train_seeds=[0, 1, 2]))
    captured: dict[str, Any] = {}

    def fake_run_protocol(protocol: Any, **kwargs: Any) -> dict[str, Any]:
        captured["protocol"] = protocol
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(module, "run_protocol", fake_run_protocol)
    run_root = tmp_path / "custom_runs"
    module.main(
        [
            str(proto_path),
            "--train-seeds",
            "0,2",
            "--run-root",
            str(run_root),
            "--methods",
            "rule",
        ]
    )
    assert captured["train_seeds"] == [0, 2]
    assert captured["run_root"] == str(run_root)
    assert captured["methods"] == ["rule"]


def test_cli_rejects_unknown_device(tmp_path: Path) -> None:
    module = _load_script("run_protocol")
    proto_path = _write(tmp_path, _protocol_dict(methods=["rule"]))
    with pytest.raises(SystemExit):
        module.main([str(proto_path), "--device", "tpu"])


# ---------------------------------------------------------------- 旧 CLI 回归


def test_e4_legacy_cli_output_structure_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = _load_script("e4_marl")
    monkeypatch.setattr(module, "write_run_meta", lambda *a, **k: None)
    out = tmp_path / "e4.json"
    module.main(["--scenarios", "crossing", "--methods", "random", "--out", str(out)])
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert set(saved) == {"config", "runs"}
    assert len(saved["runs"]) == 1
    assert set(saved["runs"][0]) == {
        "scenario",
        "method",
        "seed",
        "metrics",
        "training_history",
    }
    assert saved["config"]["full"] is False


def test_e5_cli_accepts_engine_and_device_flags() -> None:
    module = _load_script("e5_ablation")
    parser = module.build_parser()
    args = parser.parse_args([])
    assert args.engine == "fake"
    assert args.device == "cpu"
    args = parser.parse_args(["--engine", "bluesky", "--device", "cuda"])
    assert args.engine == "bluesky" and args.device == "cuda"


def test_execute_run_writes_per_seed_metrics(tmp_path: Path) -> None:
    """eval.json 必须保存逐评估种子指标，供两级聚合与评估种子级配对检验使用。"""
    protocol = load_protocol(_write(tmp_path, _protocol_dict()))
    spec = protocol.expand_runs()[0]
    run_dir = tmp_path / "run"
    result = runner.execute_run(protocol, spec, run_dir=run_dir, log=None)
    payload = json.loads((run_dir / "eval.json").read_text(encoding="utf-8"))
    assert payload["per_seed_eval_seeds"] == list(protocol.eval_seeds)
    assert "episode_return" in payload["per_seed"]
    assert len(payload["per_seed"]["episode_return"]) == len(protocol.eval_seeds)
    assert result["per_seed"]["episode_return"] == payload["per_seed"]["episode_return"]



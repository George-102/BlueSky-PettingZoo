"""实验协议：YAML 声明、校验、哈希与 run 展开（阶段二 D15）。

协议是实验的唯一入口：引擎、场景、方法、训练/评估种子、预算、训练器超参、
设备与 worker 数都在协议里声明；脚本只读协议，不再依赖散落的 CLI 默认值。
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ALLOWED_ENGINES: tuple[str, ...] = ("bluesky", "fake")
ALLOWED_DEVICES: tuple[str, ...] = ("cpu", "cuda")
ALLOWED_METHODS: tuple[str, ...] = ("random", "rule", "ippo", "mappo", "mappo_norm")

REQUIRED_KEYS: tuple[str, ...] = (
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
)
OPTIONAL_DEFAULTS: dict[str, Any] = {
    "formal": False,
    "train_seed_offset": 1000,
    "id_pool_capacity": 100,
    "sampler_workers": 1,
}
TRAINER_KEYS: tuple[str, ...] = ("hidden", "epochs", "minibatch_size", "lr", "reward_scale")


class ProtocolError(ValueError):
    """实验协议校验失败。"""


@dataclass(frozen=True)
class ScenarioEntry:
    """协议中的一个场景条目。"""

    name: str
    n_aircraft: int
    overrides: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunSpec:
    """由协议展开出的单个 run。"""

    exp: str
    scenario: str
    method: str
    seed: int
    train_steps: int
    device: str
    workers: int
    out_root: str

    def key(self) -> str:
        return f"{self.exp}/{self.scenario}/{self.method}/seed{self.seed}"

    def run_dir(self, root: str | Path) -> Path:
        return Path(root) / "runs" / self.exp / self.scenario / self.method / f"seed{self.seed}"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _int_list(value: Any, field_name: str, errors: list[str]) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        errors.append(f"{field_name} 必须是非空整数列表")
        return ()
    out: list[int] = []
    for item in value:
        if not _is_int(item):
            errors.append(f"{field_name} 必须只含整数，得到 {item!r}")
            return ()
        out.append(item)
    if len(set(out)) != len(out):
        errors.append(f"{field_name} 含重复项")
    return tuple(out)


def _parse_scenarios(value: Any, errors: list[str]) -> tuple[ScenarioEntry, ...]:
    if not isinstance(value, list) or not value:
        errors.append("scenarios 必须是非空列表")
        return ()
    entries: list[ScenarioEntry] = []
    seen: set[str] = set()
    for i, item in enumerate(value):
        if not isinstance(item, dict):
            errors.append(f"scenarios[{i}] 必须是映射")
            continue
        extra = sorted(set(item) - {"name", "n_aircraft", "overrides"})
        if extra:
            errors.append(f"scenarios[{i}] 含未知字段: {extra}")
        name = item.get("name")
        n_aircraft = item.get("n_aircraft")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"scenarios[{i}].name 必须是非空字符串")
            continue
        if name in seen:
            errors.append(f"scenarios 中场景名重复: {name}")
            continue
        seen.add(name)
        if not isinstance(n_aircraft, int) or isinstance(n_aircraft, bool) or n_aircraft <= 0:
            errors.append(f"scenarios[{i}].n_aircraft 必须是正整数，得到 {n_aircraft!r}")
            continue
        overrides = item.get("overrides", {})
        if overrides is None:
            overrides = {}
        if not isinstance(overrides, dict):
            errors.append(f"scenarios[{i}].overrides 必须是映射")
            continue
        entries.append(ScenarioEntry(name=name, n_aircraft=int(n_aircraft), overrides=dict(overrides)))
    return tuple(entries)


def _parse_methods(value: Any, errors: list[str]) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        errors.append("methods 必须是非空列表")
        return ()
    methods: list[str] = []
    for item in value:
        if item not in ALLOWED_METHODS:
            errors.append(f"methods 含未知方法: {item!r}，允许 {list(ALLOWED_METHODS)}")
            continue
        methods.append(item)
    if len(set(methods)) != len(methods):
        errors.append("methods 含重复项")
    return tuple(methods)


def _parse_steps(value: Any, scenario_names: tuple[str, ...], errors: list[str]) -> dict[str, int]:
    if not isinstance(value, dict) or not value:
        errors.append("train_steps_by_scenario 必须是非空映射")
        return {}
    out: dict[str, int] = {}
    for key, steps in value.items():
        if not _is_int(steps) or steps <= 0:
            errors.append(f"train_steps_by_scenario.{key} 必须是正整数，得到 {steps!r}")
            continue
        out[str(key)] = int(steps)
    if scenario_names:
        missing = sorted(set(scenario_names) - set(out))
        extra = sorted(set(out) - set(scenario_names))
        if missing:
            errors.append(f"train_steps_by_scenario 缺少场景预算: {missing}")
        if extra:
            errors.append(f"train_steps_by_scenario 含未声明的场景: {extra}")
    return out


def _parse_trainer(value: Any, errors: list[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        errors.append("trainer 必须是映射")
        return {}
    unknown = sorted(set(value) - set(TRAINER_KEYS))
    missing = [k for k in TRAINER_KEYS if k not in value]
    for key in unknown:
        errors.append(f"trainer 含未知字段: {key}")
    for key in missing:
        errors.append(f"trainer 缺少字段: {key}")
    out: dict[str, Any] = {}
    hidden = value.get("hidden")
    if hidden is not None:
        if not isinstance(hidden, list) or not hidden or not all(_is_int(h) and h > 0 for h in hidden):
            errors.append(f"trainer.hidden 必须是正整数列表，得到 {hidden!r}")
        else:
            out["hidden"] = [int(h) for h in hidden]
    for key in ("epochs", "minibatch_size"):
        raw = value.get(key)
        if raw is not None:
            if not _is_int(raw) or raw <= 0:
                errors.append(f"trainer.{key} 必须是正整数，得到 {raw!r}")
            else:
                out[key] = int(raw)
    for key in ("lr", "reward_scale"):
        raw = value.get(key)
        if raw is not None:
            if not _is_number(raw) or float(raw) <= 0:
                errors.append(f"trainer.{key} 必须是正数，得到 {raw!r}")
            else:
                out[key] = float(raw)
    return out


@dataclass(frozen=True)
class ExperimentProtocol:
    """一份实验协议（不可变），由 :func:`load_protocol` 从 YAML 构造。"""

    name: str
    engine: str
    scenarios: tuple[ScenarioEntry, ...]
    methods: tuple[str, ...]
    train_seeds: tuple[int, ...]
    eval_seeds: tuple[int, ...]
    train_steps_by_scenario: dict[str, int]
    rollout_steps: int
    trainer: dict[str, Any]
    device: str
    workers: int
    out_root: str
    formal: bool = False
    train_seed_offset: int = 1000
    id_pool_capacity: int = 100
    sampler_workers: int = 1
    source_path: str | None = None

    # ------------------------------------------------------------------ 构造
    @classmethod
    def from_dict(cls, data: Any) -> ExperimentProtocol:
        if not isinstance(data, dict):
            raise ProtocolError("协议必须是 YAML 映射")
        errors: list[str] = []
        for key in sorted(set(data) - set(REQUIRED_KEYS) - set(OPTIONAL_DEFAULTS)):
            errors.append(f"未知字段: {key}")
        for key in REQUIRED_KEYS:
            if key not in data:
                errors.append(f"缺少必填字段: {key}")
        if errors:
            raise ProtocolError("协议校验失败: " + "; ".join(errors))

        name = data["name"]
        if not isinstance(name, str) or not name.strip():
            errors.append("name 必须是非空字符串")

        engine = data["engine"]
        if engine not in ALLOWED_ENGINES:
            errors.append(f"engine 非法: {engine!r}，允许 {list(ALLOWED_ENGINES)}")

        device = data["device"]
        if device not in ALLOWED_DEVICES:
            errors.append(f"device 非法: {device!r}，允许 {list(ALLOWED_DEVICES)}")

        out_root = data["out_root"]
        if not isinstance(out_root, str) or not out_root.strip():
            errors.append("out_root 必须是非空字符串")

        workers = data["workers"]
        if not _is_int(workers) or workers < 1:
            errors.append(f"workers 必须是正整数，得到 {workers!r}")

        rollout_steps = data["rollout_steps"]
        if not _is_int(rollout_steps) or rollout_steps <= 0:
            errors.append(f"rollout_steps 必须是正整数，得到 {rollout_steps!r}")

        formal = data.get("formal", OPTIONAL_DEFAULTS["formal"])
        if not isinstance(formal, bool):
            errors.append(f"formal 必须是布尔值，得到 {formal!r}")

        offset = data.get("train_seed_offset", OPTIONAL_DEFAULTS["train_seed_offset"])
        if not _is_int(offset) or offset < 0:
            errors.append(f"train_seed_offset 必须是非负整数，得到 {offset!r}")

        capacity = data.get("id_pool_capacity", OPTIONAL_DEFAULTS["id_pool_capacity"])
        if not _is_int(capacity) or capacity <= 0:
            errors.append(f"id_pool_capacity 必须是正整数，得到 {capacity!r}")

        sampler_workers = data.get("sampler_workers", OPTIONAL_DEFAULTS["sampler_workers"])
        if not _is_int(sampler_workers) or sampler_workers < 1:
            errors.append(f"sampler_workers 必须是正整数，得到 {sampler_workers!r}")

        scenarios = _parse_scenarios(data["scenarios"], errors)
        methods = _parse_methods(data["methods"], errors)
        train_seeds = _int_list(data["train_seeds"], "train_seeds", errors)
        eval_seeds = _int_list(data["eval_seeds"], "eval_seeds", errors)
        steps = _parse_steps(
            data["train_steps_by_scenario"], tuple(s.name for s in scenarios), errors
        )
        trainer = _parse_trainer(data["trainer"], errors)

        if errors:
            raise ProtocolError("协议校验失败: " + "; ".join(errors))

        protocol = cls(
            name=str(name),
            engine=str(engine),
            scenarios=scenarios,
            methods=methods,
            train_seeds=train_seeds,
            eval_seeds=eval_seeds,
            train_steps_by_scenario=steps,
            rollout_steps=int(rollout_steps),
            trainer=trainer,
            device=str(device),
            workers=int(workers),
            out_root=str(out_root),
            formal=bool(formal),
            train_seed_offset=int(offset),
            id_pool_capacity=int(capacity),
            sampler_workers=int(sampler_workers),
        )
        protocol.validate()
        return protocol

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentProtocol:
        path = Path(path)
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise
        except yaml.YAMLError as exc:  # pragma: no cover - 错误路径
            raise ProtocolError(f"协议 YAML 解析失败: {exc}") from exc
        protocol = cls.from_dict(raw)
        return cls(**{**protocol.__dict__, "source_path": str(path)})

    # ------------------------------------------------------------------ 语义校验
    def validate(self) -> None:
        errors: list[str] = []
        for scenario in self.scenarios:
            if scenario.n_aircraft > self.id_pool_capacity:
                errors.append(
                    f"scenario {scenario.name!r} 的 n_aircraft={scenario.n_aircraft} "
                    f"超过 id_pool_capacity={self.id_pool_capacity}"
                )
        overlap = sorted(self.training_scenario_seeds() & set(self.eval_seeds))
        if overlap:
            errors.append(
                f"训练期场景种子（train_seed_offset + 训练种子 + rollout 序号）与评估种子重叠: {overlap}；"
                "请调整 train_seed_offset 或 eval_seeds"
            )
        if self.formal and self.engine != "bluesky":
            errors.append(
                f"formal 协议必须使用 engine=bluesky，当前 engine={self.engine!r}；"
                "fake 引擎仅用于测试与冒烟，不得写入正式结果目录"
            )
        if errors:
            raise ProtocolError("协议校验失败: " + "; ".join(errors))

    # ------------------------------------------------------------------ 派生
    def training_scenario_seeds(self) -> set[int]:
        """训练期实际使用的场景种子集合（与 run_training 的种子递增规则一致）。"""
        out: set[int] = set()
        for steps in self.train_steps_by_scenario.values():
            n_rollouts = math.ceil(steps / self.rollout_steps)
            for seed in self.train_seeds:
                out.update(self.train_seed_offset + seed + i for i in range(n_rollouts))
        return out

    def expand_runs(self) -> list[RunSpec]:
        runs: list[RunSpec] = []
        for scenario in self.scenarios:
            for method in self.methods:
                for seed in self.train_seeds:
                    runs.append(
                        RunSpec(
                            exp=self.name,
                            scenario=scenario.name,
                            method=method,
                            seed=int(seed),
                            train_steps=int(self.train_steps_by_scenario[scenario.name]),
                            device=self.device,
                            workers=self.workers,
                            out_root=self.out_root,
                        )
                    )
        return runs

    def to_dict(self) -> dict[str, Any]:
        """规范化字典（用于哈希与归档；不含来源路径）。"""
        return {
            "name": self.name,
            "engine": self.engine,
            "formal": self.formal,
            "device": self.device,
            "workers": self.workers,
            "out_root": self.out_root,
            "scenarios": [
                {"name": s.name, "n_aircraft": s.n_aircraft, "overrides": s.overrides}
                for s in self.scenarios
            ],
            "methods": list(self.methods),
            "train_seeds": list(self.train_seeds),
            "eval_seeds": list(self.eval_seeds),
            "train_seed_offset": self.train_seed_offset,
            "id_pool_capacity": self.id_pool_capacity,
            "sampler_workers": self.sampler_workers,
            "train_steps_by_scenario": dict(self.train_steps_by_scenario),
            "rollout_steps": self.rollout_steps,
            "trainer": dict(self.trainer),
        }

    def sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_protocol(path: str | Path) -> ExperimentProtocol:
    """从 YAML 文件加载并校验协议。"""
    return ExperimentProtocol.from_yaml(path)

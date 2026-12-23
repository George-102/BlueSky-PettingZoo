"""BlueSkyParallelEnv：PettingZoo Parallel API 环境门面。"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from pettingzoo.utils.env import ParallelEnv

from bluesky_pettingzoo.agents.manager import AgentManager
from bluesky_pettingzoo.config.config import ConfigSchema, EnvConfig
from bluesky_pettingzoo.config.registry import ComponentRegistry
from bluesky_pettingzoo.core.clock import SimClock
from bluesky_pettingzoo.core.events import EventBus
from bluesky_pettingzoo.core.types import (
    ActionBatch,
    AircraftEntered,
    AircraftSpec,
    EngineAdapter,
    EpisodeRecord,
    MetricsSink,
    StateSnapshot,
)
from bluesky_pettingzoo.scenarios.registry import ScenarioRegistry
from bluesky_pettingzoo.scenarios.spec import FlightPlanSpec, ScenarioInstance


class BlueSkyParallelEnv(ParallelEnv):
    metadata = {"name": "bluesky_pettingzoo", "render_modes": [], "is_parallelizable": True}

    def __init__(
        self,
        config: EnvConfig | dict[str, Any] | None = None,
        engine: str | EngineAdapter = "fake",
        scenario: str | None = None,
        recorder: MetricsSink | None = None,
        scenario_provider: ScenarioRegistry | None = None,
    ) -> None:
        super().__init__()
        if isinstance(config, EnvConfig):
            cfg = config
        else:
            cfg = EnvConfig.from_dict(config)
        ConfigSchema.validate(cfg)
        self.config = cfg
        sim = cfg.simulation
        self._clock = SimClock(float(sim["dt_sim"]), float(sim["decision_interval"]))
        self._agent_manager = AgentManager()
        self._event_bus = EventBus()
        self._event_bus.subscribe(self._agent_manager)
        self._registry = ComponentRegistry(cfg)
        self._obs_builder = self._registry.build_observation()
        self._translator = self._registry.build_action_translator()
        self._reward_system = self._registry.build_reward_system()
        self._termination = self._registry.build_termination_manager()
        self._engine: EngineAdapter = self._registry.build_engine(engine)
        self._scenarios = scenario_provider or ScenarioRegistry(cfg)
        self._scenario_name = scenario or str(cfg.scenario["name"])
        self._recorder = recorder
        if recorder is not None:
            self._event_bus.subscribe(recorder)  # type: ignore[arg-type]

        # 固定 ID 池（possible_agents 在环境生命周期内不变）
        template = self._scenarios.build(
            self._scenario_name,
            int(cfg.scenario["seed"]),
            n_aircraft=int(cfg.scenario["n_aircraft"]),
            density=str(cfg.scenario["density"]),
            difficulty=str(cfg.scenario["difficulty"]),
        )
        self.possible_agents: list[str] = [f.flight_id for f in template.flights]
        self.agents: list[str] = []
        obs_space = self._obs_builder.space()
        act_space = self._translator.space()
        self.observation_spaces = {a: obs_space for a in self.possible_agents}
        self.action_spaces = {a: act_space for a in self.possible_agents}
        self._scenario: ScenarioInstance | None = None
        self._fingerprint = ""
        self._snap: StateSnapshot | None = None
        self._created: set[str] = set()
        self._episode_id = 0
        self._seed = int(cfg.scenario["seed"])
        self._action_log: list[dict[str, Any]] = []
        self._closed = False

    # ------------------------------------------------------------------ 属性
    @property
    def scenario_fingerprint(self) -> str:
        return self._fingerprint

    @property
    def sim_time(self) -> float:
        return self._clock.sim_time()

    @property
    def step_count(self) -> int:
        return self._clock.step_count

    def last_snapshot(self) -> StateSnapshot:
        if self._snap is None:
            raise RuntimeError("environment not reset")
        return self._snap

    def observation_space(self, agent: str):
        return self.observation_spaces[agent]

    def action_space(self, agent: str):
        return self.action_spaces[agent]

    def state(self) -> np.ndarray:
        """全局状态：固定形状 1 + 13N（N = possible_agents 数量），按槽位顺序排列。"""
        if self._snap is None:
            raise RuntimeError("environment not reset")
        snap = self._snap
        n = len(self.possible_agents)
        out = np.zeros(1 + 13 * n, dtype=np.float32)
        out[0] = snap.sim_time
        lookup = {aid: i for i, aid in enumerate(snap.ids)}
        active = np.zeros(n, dtype=np.float64)
        fields = (
            "x", "y", "alt", "gs", "hdg", "vs",
            "target_hdg", "target_spd", "target_alt", "target_vs",
            "progress", "dist_to_goal",
        )
        blocks = {f: np.zeros(n, dtype=np.float64) for f in fields}
        for slot, aid in enumerate(self.possible_agents):
            j = lookup.get(aid)
            if j is None:
                continue
            active[slot] = float(snap.active[j])
            for f in fields:
                blocks[f][slot] = float(getattr(snap, f)[j])
        out[1 : 1 + n] = active
        offset = 1 + n
        for f in fields:
            out[offset : offset + n] = blocks[f]
            offset += n
        return out

    def render(self) -> None:
        return None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._engine.close()
        finally:
            self._event_bus.clear()

    # ------------------------------------------------------------------ 内部
    def _make_spec(self, flight: FlightPlanSpec) -> AircraftSpec:
        wp0 = flight.waypoints[0]
        return AircraftSpec(
            aircraft_id=flight.flight_id,
            lat=wp0.lat,
            lon=wp0.lon,
            alt=wp0.alt,
            gs=flight.cruise_speed,
            hdg=0.0,
            vs=0.0,
            waypoints=list(flight.waypoints),
            cruise_speed=flight.cruise_speed,
            cruise_alt=flight.cruise_alt,
        )

    def _make_info(
        self,
        agent: str,
        snap: StateSnapshot,
        mask: Any,
        terms: dict[str, float],
        reason: str | None,
        clipped: list[bool],
        newly_activated: bool,
    ) -> dict[str, Any]:
        idx = snap.index_of(agent)
        return {
            "action_mask": mask.for_agent(idx),
            "reward_terms": dict(terms),
            "termination_reason": reason,
            "action_clipped": list(clipped),
            "newly_activated": bool(newly_activated),
        }

    # ------------------------------------------------------------------ reset
    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, Any]]]:
        opts = dict(options or {})
        eff_seed = int(seed) if seed is not None else int(self.config.scenario["seed"])
        name = str(opts.get("scenario", self._scenario_name))
        density = str(opts.get("density", self.config.scenario["density"]))
        difficulty = str(opts.get("difficulty", self.config.scenario["difficulty"]))
        scenario = self._scenarios.build(
            name,
            eff_seed,
            n_aircraft=len(self.possible_agents),
            density=density,
            difficulty=difficulty,
            jitter_scale=float(
                opts.get("jitter_scale", self.config.scenario.get("jitter_scale", 1.0))
            ),
        )
        self._scenario = scenario
        self._fingerprint = scenario.fingerprint
        self._seed = eff_seed
        self._episode_id += 1
        self._action_log = []
        self._created = set()
        self._clock.reset()
        self._engine.reset(eff_seed)
        self._agent_manager.initialize(scenario, sim_time=0.0)
        self._termination.reset(self._agent_manager.all_ids())
        self._reward_system.reset()
        # 创建 t=0 立即进入的航班
        for flight in scenario.flights:
            if flight.flight_id in self._agent_manager.active_ids():
                self._engine.create_aircraft(self._make_spec(flight))
                self._created.add(flight.flight_id)
        snap = self._engine.snapshot()
        self._snap = snap
        active = self._agent_manager.active_ids()
        self.agents = list(active)
        obs = self._obs_builder.build(snap, active)
        mask = self._translator.mask(snap)
        infos: dict[str, dict[str, Any]] = {}
        zero_terms = {name: 0.0 for name in self._reward_system.term_names()}
        for aid in active:
            infos[aid] = self._make_info(
                aid, snap, mask, zero_terms, None, [False, False, False], False
            )
        return obs, infos

    # ------------------------------------------------------------------ step
    def step(
        self, actions: dict[str, np.ndarray]
    ) -> tuple[
        dict[str, dict[str, np.ndarray]],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        if self._snap is None or self._scenario is None:
            raise RuntimeError("environment not reset")
        acting = list(self.agents)
        if not acting:
            raise RuntimeError("episode finished; call reset() before step()")
        # 1) 校验动作字典
        if set(actions.keys()) != set(acting):
            raise ValueError(
                f"actions keys must equal env.agents: expected {sorted(acting)}, "
                f"got {sorted(actions.keys())}"
            )
        for aid in acting:
            act = np.asarray(actions[aid])
            if not self.action_spaces[aid].contains(act):
                raise ValueError(f"action for {aid} not in action space: {act!r}")
        snap_t = self._snap
        actions_batch = ActionBatch.from_dict(actions, acting, snap_t)
        # 2) 按 S_t 裁剪并下发指令
        cmds = self._translator.translate(actions, snap_t)
        self._engine.apply_commands(cmds)
        t_submit = time.time()
        # 3) 子步推进（期间创建到期进入的航班并累积事件）
        events: list[Any] = []
        n_sub = self._clock.n_substeps
        dt = self._clock.dt_sim
        base_t = self._clock.sim_time()
        scenario = self._scenario
        for i in range(n_sub):
            t_after = base_t + (i + 1) * dt
            for flight in scenario.flights:
                if flight.flight_id in self._created:
                    continue
                if flight.entry_time <= t_after + 1e-9:
                    self._engine.create_aircraft(self._make_spec(flight))
                    self._created.add(flight.flight_id)
                    events.append(AircraftEntered(float(flight.entry_time), flight.flight_id))
            events.extend(self._engine.advance(dt))
        t_exec = time.time()
        boundary_t = base_t + n_sub * dt
        # 4) 分发事件 -> AgentManager 更新生命周期（新激活记录在 newly_activated）
        self._event_bus.dispatch(events, sim_time=boundary_t)
        snap_next = self._engine.snapshot()
        activated = [
            a for a in self._agent_manager.newly_activated() if a not in acting
        ]
        returned_ids = acting + activated
        # 5) 观测（acting 含本步终止者 + activated）
        obs = self._obs_builder.build(snap_next, returned_ids)
        # 6) 奖励（仅 acting）
        rewards, terms = self._reward_system.compute(
            snap_next, snap_t, events, acting, actions_batch
        )
        zero_terms = {name: 0.0 for name in self._reward_system.term_names()}
        for aid in activated:
            rewards[aid] = 0.0
            terms[aid] = dict(zero_terms)
        # 7) 终止与截断（仅 acting）
        terminations, truncations, reasons = self._termination.judge(
            snap_next, events, acting, self._agent_manager.activated_at()
        )
        for aid in activated:
            terminations[aid] = False
            truncations[aid] = False
            reasons[aid] = None
        self._agent_manager.apply_terminations(
            terminations, truncations, reasons, snap_next.sim_time
        )
        # 8) 下一步掩码（基于 S_next）
        mask_next = self._translator.mask(snap_next)
        infos: dict[str, dict[str, Any]] = {}
        for aid in returned_ids:
            idx = snap_next.index_of(aid)
            clipped = (
                [bool(x) for x in cmds.clipped[idx]] if aid in acting else [False, False, False]
            )
            infos[aid] = self._make_info(
                aid,
                snap_next,
                mask_next,
                terms.get(aid, zero_terms),
                reasons.get(aid),
                clipped,
                aid in activated,
            )
        # 9) 更新 agents / 时钟 / 缓存
        active_set = set(self._agent_manager.active_ids())
        self.agents = [a for a in returned_ids if a in active_set]
        self._clock.advance()
        self._snap = snap_next
        if abs(snap_next.sim_time - self._clock.sim_time()) > 1e-6:
            raise AssertionError(
                f"sim_time mismatch: engine={snap_next.sim_time} clock={self._clock.sim_time()}"
            )
        self._action_log.append(
            {
                "sim_time": float(snap_t.sim_time),
                "submitted_at": t_submit,
                "executed_at": t_exec,
                "actions": {a: [int(x) for x in np.asarray(actions[a]).reshape(-1)] for a in acting},
                "clipped": {a: [bool(x) for x in cmds.clipped[snap_t.index_of(a)]] for a in acting},
            }
        )
        # 10) 记录
        if self._recorder is not None:
            self._recorder.on_step(
                snap_next, obs, rewards, terms, terminations, truncations, infos
            )
            if not self.agents:
                record = EpisodeRecord(
                    episode_id=self._episode_id,
                    seed=self._seed,
                    scenario_fingerprint=self._fingerprint,
                    steps=self._clock.step_count,
                    metrics={},
                    action_log=list(self._action_log),
                )
                self._recorder.on_episode_end(record)
        return obs, rewards, terminations, truncations, infos

"""同步时钟。"""
from __future__ import annotations


class SimClock:
    """维护仿真步长、决策间隔与步数，强制整数倍约束。"""

    def __init__(self, dt_sim: float, decision_interval: float) -> None:
        self.dt_sim = float(dt_sim)
        self.decision_interval = float(decision_interval)
        self.n_substeps = 0
        self.step_count = 0
        self.validate()
        self.reset()

    def validate(self) -> None:
        if self.dt_sim <= 0 or self.decision_interval <= 0:
            raise ValueError("dt_sim and decision_interval must be positive")
        ratio = self.decision_interval / self.dt_sim
        if abs(ratio - round(ratio)) > 1e-9:
            raise ValueError(
                f"decision_interval / dt_sim must be an integer, got "
                f"{self.decision_interval}/{self.dt_sim}"
            )
        self.n_substeps = int(round(ratio))

    def reset(self) -> None:
        self.step_count = 0

    def advance(self) -> None:
        self.step_count += 1

    def sim_time(self) -> float:
        return self.step_count * self.decision_interval

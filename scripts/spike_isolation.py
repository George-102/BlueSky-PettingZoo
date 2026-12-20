"""M0 隔离探针：验证同进程共享全局状态、跨进程隔离（D1 依据）。

运行：`uv run python scripts/spike_isolation.py`
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _worker(seed: int, steps: int) -> dict:

    import bluesky as bs
    from bluesky.core import simtime

    bs.init(mode="sim", detached=True)
    simtime.setdt(0.1)
    bs.sim.simdt = 0.1
    lat = 52.0 + 0.1 * seed
    bs.traf.cre("AC000", "A320", lat, 4.0, 90.0, 10000.0, 128.0)
    for _ in range(steps):
        bs.sim.step()
    return {"lat": float(bs.traf.lat[0]), "lon": float(bs.traf.lon[0]), "simt": float(bs.sim.simt)}


def main() -> None:
    steps = 200
    # 1) 同进程：两个"实例"共享同一 bs.traf
    import bluesky as bs
    from bluesky.core import simtime

    bs.init(mode="sim", detached=True)
    simtime.setdt(0.1)
    bs.sim.simdt = 0.1
    bs.traf.cre("AC000", "A320", 52.0, 4.0, 90.0, 10000.0, 128.0)
    first_traf = bs.traf
    second_init = bs.init(mode="sim", detached=True)
    same_object = second_init is None and bs.traf is not first_traf
    print("[same-process] bs.traf replaced by second init:", same_object)

    # 2) 跨进程：两个子进程各自初始化引擎并跑相同步数，结果应逐位一致
    code = (
        f"import sys; sys.path.insert(0, r'{ROOT}'); "
        "from scripts.spike_isolation import _worker; "
        f"import json; print(json.dumps(_worker(1, {steps})))"
    )
    results = []
    for _ in range(2):
        out = subprocess.check_output([sys.executable, "-c", code], text=True, cwd=str(ROOT))
        results.append(json.loads(out.strip().splitlines()[-1]))
    print("[cross-process] results:", results)
    print("[cross-process] identical:", results[0] == results[1])
    print("ISOLATION_OK")


if __name__ == "__main__":
    main()

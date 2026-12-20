"""30 Hz loop: policy (sim units) -> CommandLayer -> backend (RealCello / SimCello), with logging.

policy(obs_sim7, t) returns the next sim command (7 values) or None when finished.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import mapping
from cello_io import Monitor
from command_layer import CommandLayer

FPS = 30
NAMES = [f"Motor_{i}" for i in range(6)] + ["gripper"]
LOG_DIR = Path(__file__).resolve().parent / "logs"


class Stop(Exception):
    pass


class Runner:
    def __init__(self, backend, layer: CommandLayer, monitor: Monitor | None = None,
                 realtime=True, log_name: str | None = None, stop_on_guard=True):
        self.backend, self.layer, self.monitor = backend, layer, monitor
        self.realtime, self.stop_on_guard = realtime, stop_on_guard
        self.rows = []
        self.log_path = None
        if log_name:
            LOG_DIR.mkdir(exist_ok=True)
            self.log_path = LOG_DIR / f"{log_name}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        self.t0 = None
        self.n_clamped = [0] * 7
        self.n_slewed = [0] * 7
        self.max_track_err = [0.0] * 7

    def start(self):
        real, _ = self.backend.read()
        self.layer.reset(real)
        self.backend.enable(self.layer.limits.bounds)
        self.t0 = time.monotonic()
        self.sim_t = 0.0
        return real

    def _now(self):
        return time.monotonic() - self.t0 if self.realtime else self.sim_t

    def step(self, sim_cmd, phase="run"):
        tick_start = time.monotonic()
        real, extra = self.backend.read()
        t = self._now()
        if phase == "run":
            for i in range(7):     # measured vs the target sent one tick ago
                self.max_track_err[i] = max(self.max_track_err[i], float(abs(real[i] - self.layer.last[i])))
        tk = self.layer(sim_cmd, 1.0 / FPS)
        if tk.guard and self.stop_on_guard:
            raise Stop(f"workspace guard: {tk.guard}")
        if self.monitor:
            problem = self.monitor.check(t, real, tk.target, extra)
            if problem:
                raise Stop(problem)
        self.backend.send(tk.target)
        for i in tk.clamped:
            self.n_clamped[i] += 1
        for i in tk.slewed:
            self.n_slewed[i] += 1
        row = {"t": round(t, 4), "phase": phase}
        row.update({f"obs_{n}": round(v, 2) for n, v in zip(NAMES, real)})
        row.update({f"cmd_sim_{n}": round(float(v), 3) for n, v in zip(NAMES, sim_cmd)})
        row.update({f"target_{n}": round(v, 3) for n, v in zip(NAMES, tk.target)})
        for k in ("current_A", "status"):
            if k in extra:
                row.update({f"{k}_{n}": v for n, v in zip(NAMES, extra[k])})
        row["clamped"] = "".join(map(str, tk.clamped))
        row["slewed"] = "".join(map(str, tk.slewed))
        row["guard"] = tk.guard or ""
        self.rows.append(row)
        if self.realtime:
            time.sleep(max(0.0, 1.0 / FPS - (time.monotonic() - tick_start)))
        self.sim_t += 1.0 / FPS
        return real

    def move_to(self, sim7, speed_deg_s=20.0, timeout_s=30.0, tol_deg=1.0):
        """Slow approach to a pose (all axes at one reduced slew limit), then settle."""
        saved = self.layer.limits.speed_deg_s
        self.layer.limits.speed_deg_s = [speed_deg_s] * 7
        try:
            t_end = self._now() + timeout_s
            while not self.layer.reached(sim7, 1e-3):
                if self._now() > t_end:
                    raise Stop("move_to timed out")
                self.step(sim7, "approach")
            settle_end = self._now() + 3.0
            while self._now() < settle_end:
                real = self.step(sim7, "settle")
                want, _ = self.layer.desired(sim7)
                if all(abs(r - w) <= tol_deg for r, w in zip(real[:6], want[:6])):
                    break
        finally:
            self.layer.limits.speed_deg_s = saved

    def run(self, policy, max_s=60.0):
        obs = mapping.real_to_sim(self.backend.read()[0], self.layer.m)
        t_start = self._now()
        while self._now() - t_start < max_s:
            cmd = policy(obs, self._now() - t_start)
            if cmd is None:
                return
            real = self.step(cmd)
            obs = mapping.real_to_sim(real, self.layer.m)

    def save(self):
        if self.log_path and self.rows:
            keys = list(dict.fromkeys(k for r in self.rows for k in r))
            with self.log_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(self.rows)
        return self.log_path

    def summary(self) -> str:
        n = len(self.rows)
        return (f"frames {n}; clamped per axis {self.n_clamped}; slew-limited per axis {self.n_slewed}; "
                f"max |measured - target| per axis {[round(e, 1) for e in self.max_track_err]}")

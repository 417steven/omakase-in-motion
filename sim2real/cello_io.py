"""Backends behind the command layer: the real Cello, or the omakase MuJoCo sim.

Both speak real calibrated degrees (7 values) so the same runner drives either:
    read()        -> (real7, extra)   measured pose; extra = per-axis current/status (real only)
    send(real7)   -> None             one sync-move target
    close()

SimCello converts targets back with mapping.real_to_sim and steps the sim, so a run on it
exercises the full sim -> real -> sim round trip, the clamps and the slew limits.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "hardware-checks"))
import mapping  # noqa: E402

STALL_BIT, POWER_BIT = 0x04, 0x40          # same as gripper_panel.py
LOAD_BITS = STALL_BIT | POWER_BIT
VOLTAGE_RANGE = (10.0, 13.0)


def usb_serial_ports() -> list[str]:
    from serial.tools import list_ports
    return [p.device for p in list_ports.comports() if "CH340" in (p.description or "") or p.vid == 0x1A86]


def cello_port_from_panel() -> str | None:
    """the panel's last follower port if it still exists; otherwise the only USB-serial port
    (CH340 adapters have no serial number, so the COM number follows the USB socket)"""
    present = usb_serial_ports()
    metas = sorted((HERE.parent / "hardware-checks" / "demos").glob("episode_*.json"))
    for meta in reversed(metas):
        try:
            port = json.loads(meta.read_text(encoding="utf-8"))["ports"]["follower"]
        except (OSError, ValueError, KeyError):
            continue
        if port in present:
            return port
        break
    if len(present) == 1:
        print(f"Cello port: {present[0]} (the only USB-serial port)")
        return present[0]
    return None


def violin_check(real7) -> None:
    """Refuse to drive an arm whose pose matches the Violin's last saved pose (swapped COM)."""
    try:
        last = json.loads((HERE.parent / "hardware-checks" / "last_pose.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    dist = {r: max(abs(real7[i] - last[r][str(i)]) for i in range(7)) for r in ("cello", "violin") if r in last}
    if dist.get("violin", 999) < 1.0 and dist.get("cello", 999) > 3.0:
        raise RuntimeError(f"this port reads the VIOLIN's last pose ({dist}); wrong COM port")


class RealCello:
    def __init__(self, port: str | None = None, motion_time_ms=50, acceleration_ms=20, dry_run=False):
        from bounded_base_follow import FOLLOWER_CAL, calibration
        from relative_arm_follow import ArmBus, load_last_pose

        self.port = port or cello_port_from_panel()
        if not self.port:
            raise RuntimeError("no --port and no panel episode to take the Cello port from")
        self.calibration = calibration(FOLLOWER_CAL)
        self.calibration_file = FOLLOWER_CAL.name
        self.dry_run = dry_run
        try:
            self.bus = ArmBus(self.port, include_gripper=True,
                              motion_time_ms=motion_time_ms, acceleration_ms=acceleration_ms)
        except Exception as e:
            raise RuntimeError(f"cannot open {self.port} (close the gripper panel first?): {e}") from e
        self.bus.fault_mask = 0xFE & ~LOAD_BITS
        self.bus.voltage_range = VOLTAGE_RANGE
        state = self.bus.align_to_calibration(self.calibration, load_last_pose("cello"))
        self.start_pose = [state[i]["angle_deg"] for i in range(7)]
        violin_check(self.start_pose)
        self.last_read = list(self.start_pose)

    def enable(self, bounds) -> None:
        """Arm the bus: targets are refused outside `bounds` (7 x (lo, hi))."""
        self.bus.bounds = {i: tuple(bounds[i]) for i in range(7)}
        self.bus.execute = not self.dry_run

    def read(self):
        st = self.bus.arm_state()
        self.last_read = [st[i]["angle_deg"] for i in range(7)]
        extra = {"current_A": [st[i]["current_A"] for i in range(7)],
                 "status": [st[i]["status_raw"] for i in range(7)]}
        return list(self.last_read), extra

    def send(self, real7) -> None:
        if self.dry_run:
            return
        self.bus.targets({i: float(real7[i]) for i in range(7)})

    def close(self) -> None:
        from relative_arm_follow import save_last_pose
        try:
            self.bus.execute = False
            save_last_pose({"cello": {i: v for i, v in enumerate(self.last_read)}})
        finally:
            self.bus.close()


class SimCello:
    """Omakase MuJoCo arm as a stand-in for the Cello (no belt / sushi logic needed).

    env: an omakase SushiEnv or FragileSushiEnv, already reset. send() steps it one frame.
    """

    def __init__(self, env, m: dict | None = None):
        sys.path.insert(0, str((HERE.parent if (HERE.parent / "omakase").is_dir() else HERE.parent / "omakase-in-motion")))
        from omakase.env import gripper_q_to_pos
        self.env, self.m = env, m or mapping.load()
        self._q2pos = gripper_q_to_pos
        self.dry_run = False
        self.port = "sim"
        self.calibration_file = None
        self.last_obs = None

    def enable(self, bounds) -> None:
        pass

    def sim_state(self):
        d = self.env.data
        q = np.rad2deg([d.qpos[a] for a in self.env.arm_qadr])
        g = float(self._q2pos(d.qpos[self.env.model.joint("joint7_left").qposadr[0]]))
        return list(q) + [g]

    def read(self):
        return mapping.sim_to_real(self.sim_state(), self.m), {}

    def send(self, real7) -> None:
        self.last_obs, _ = self.env.step(mapping.real_to_sim(list(real7), self.m))

    def close(self) -> None:
        pass


class Monitor:
    """Stop conditions checked every tick on the measured state (real degrees)."""

    def __init__(self, bounds, track_limit_deg=20.0, track_s=0.5, load_s=1.0, range_margin_deg=8.0):
        self.bounds, self.track_limit, self.track_s = bounds, track_limit_deg, track_s
        self.load_s, self.margin = load_s, range_margin_deg
        self.track_since, self.load_since = {}, {}

    def check(self, now, measured, target, extra) -> str | None:
        for i in range(7):
            lo, hi = self.bounds[i]
            if not lo - self.margin <= measured[i] <= hi + self.margin:
                return f"axis {i} measured {measured[i]:.1f} deg outside range"
        for i in range(6):                         # gripper may be blocked by the object
            if abs(measured[i] - target[i]) > self.track_limit:
                if now - self.track_since.setdefault(i, now) > self.track_s:
                    return f"axis {i} lags target by {measured[i] - target[i]:+.1f} deg (blocked?)"
            else:
                self.track_since.pop(i, None)
        for i, s in enumerate(extra.get("status", [])):
            if i < 6 and s & LOAD_BITS:
                if now - self.load_since.setdefault(i, now) > self.load_s:
                    return f"axis {i} stall/power flag for > {self.load_s}s"
            else:
                self.load_since.pop(i, None)
        return None

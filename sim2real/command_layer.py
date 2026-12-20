"""Sim command -> real Cello target, with limits. Pure logic, no I/O.

A sim command is 7 numbers in omakase units: Motor_0..5 in degrees, gripper 0 (open) .. 100
(closed). The real target is 7 calibrated servo degrees (what ArmBus.targets takes).

Each tick:
  1. clip the sim gripper to 0..100, convert with mapping.sim_to_real
  2. clamp every axis to the allowed range (real calibrated range minus a margin, intersected
     with the sim joint limits; the gripper stops short of the closed hard stop)
  3. limit the target change per tick (deg/s slew limit per axis)
  4. optional workspace guard: FK of the target, TCP must stay above the belt / table

The layer never sends anything; RealCello / SimCello do that.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mapping  # noqa: E402

SIM_JOINT_LIMIT_DEG = [(-130.0, 130.0), (-90.0, 90.0), (-90.0, 90.0),
                       (-130.0, 130.0), (-90.0, 90.0), (-130.0, 130.0)]


def real_ranges(calibration_data: dict) -> list[tuple[float, float]]:
    """Calibrated range per axis in degrees, from a follower calibration json."""
    out = []
    for i in range(7):
        c = calibration_data["gripper" if i == 6 else f"Motor_{i}"]
        out.append((c["range_min"] * 360 / 4096 - 180, c["range_max"] * 360 / 4096 - 180))
    return out


@dataclass
class Limits:
    bounds: list            # 7 x (lo, hi), real degrees
    speed_deg_s: list       # 7 slew limits

    @staticmethod
    def build(calibration_data: dict, m: dict, arm_margin_deg=3.0, arm_speed=90.0, grip_speed=150.0,
              grip_closed_min_deg=4.0) -> "Limits":
        rr = real_ranges(calibration_data)
        bounds = []
        for i in range(6):
            s, o = m["sign"][i], m["offset_deg"][i]
            a, b = sorted(((SIM_JOINT_LIMIT_DEG[i][0] - o) / s, (SIM_JOINT_LIMIT_DEG[i][1] - o) / s))
            bounds.append((max(rr[i][0] + arm_margin_deg, a), min(rr[i][1] - arm_margin_deg, b)))
        g_open = mapping.sim_to_real([0] * 6 + [0.0], m)[6]
        g_closed = mapping.sim_to_real([0] * 6 + [100.0], m)[6]
        lo, hi = sorted((g_open, g_closed))
        bounds.append((max(lo, grip_closed_min_deg, rr[6][0] + 1.0), min(hi, rr[6][1] - 1.0)))
        return Limits(bounds, [arm_speed] * 6 + [grip_speed])

    def including(self, pose7) -> "Limits":
        """Widen bounds so a resting pose outside them (e.g. the folded reset pose) is legal;
        motion can then only go back toward the allowed range."""
        b = [(float(min(lo, p)), float(max(hi, p))) for (lo, hi), p in zip(self.bounds, pose7)]
        return Limits(b, list(self.speed_deg_s))


class WorkspaceGuard:
    """FK of a sim joint command through the omakase MuJoCo model (world = sim frame).

    Rejects a command whose TCP would go below `belt_floor` while above the belt, or below
    `table_floor` elsewhere, or whose wrist/forearm bodies would go below the table.
    The TCP is the pad centre; the pads reach 10 mm below it.
    """

    def __init__(self, scene_path: Path = HERE / "real_scene.json", pad_below_tcp=0.010, clearance=0.004):
        import mujoco
        sys.path.insert(0, str((HERE.parent if (HERE.parent / "omakase").is_dir() else HERE.parent / "omakase-in-motion")))
        from omakase.scene import SceneCfg, build_xml
        sc = json.loads(scene_path.read_text(encoding="utf-8"))
        self.mujoco = mujoco
        self.m = mujoco.MjModel.from_xml_string(build_xml(SceneCfg()))
        self.d = mujoco.MjData(self.m)
        self.qadr = [self.m.joint(f"joint{i}").qposadr[0] for i in range(1, 7)]
        self.tcp = self.m.site("tcp").id
        self.bodies = [self.m.body(f"link{i}").id for i in (3, 4, 5, 6)]
        table = -sc["base_bottom_above_table_m"]
        self.belt_x = (sc["belt_centerline_x_m"] - sc["belt_width_m"] / 2 - 0.02,
                       sc["belt_centerline_x_m"] + sc["belt_width_m"] / 2 + 0.02)
        self.belt_floor = sc["belt_height_m"] + pad_below_tcp + clearance
        self.table_floor = table + pad_below_tcp + clearance
        self.body_floor = table + 0.02

    def fk(self, sim6_deg):
        self.d.qpos[self.qadr] = np.deg2rad(sim6_deg)
        self.mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.tcp].copy()

    def margin(self, sim6_deg) -> tuple[float, str]:
        """Smallest clearance (m) over all constraints and which one it is; < 0 = violated."""
        p = self.fk(sim6_deg)
        floor = self.belt_floor if self.belt_x[0] <= p[0] <= self.belt_x[1] else self.table_floor
        worst = (p[2] - floor, f"TCP z {p[2]*1000:.0f} mm vs floor {floor*1000:.0f} mm at x {p[0]*1000:.0f} mm")
        for b in self.bodies:
            z = self.d.xpos[b][2]
            if z - self.body_floor < worst[0]:
                worst = (z - self.body_floor, f"{self.m.body(b).name} z {z*1000:.0f} mm vs table clearance")
        return worst

    def check(self, sim6_deg, prev_sim6_deg=None) -> str | None:
        """Problem text if the command violates a constraint and does not reduce the violation
        (a start pose that is already low, e.g. folded, may still move up and out)."""
        mg, what = self.margin(sim6_deg)
        if mg >= 0:
            return None
        if prev_sim6_deg is not None and mg >= self.margin(prev_sim6_deg)[0] - 1e-4:
            return None
        return what


@dataclass
class Tick:
    target: list            # real degrees actually commanded
    clamped: list           # axes clamped by bounds this tick
    slewed: list            # axes limited by the slew rate this tick
    guard: str | None = None


@dataclass
class CommandLayer:
    m: dict
    limits: Limits
    guard: WorkspaceGuard | None = None
    last: list = field(default_factory=list)

    def reset(self, current_real7):
        self.last = [float(v) for v in current_real7]

    def desired(self, sim7) -> tuple[list, list]:
        s = [float(v) for v in sim7]
        s[6] = min(100.0, max(0.0, s[6]))
        real = mapping.sim_to_real(s, self.m)
        out, clamped = [], []
        for i, (v, (lo, hi)) in enumerate(zip(real, self.limits.bounds)):
            c = min(hi, max(lo, v))
            if abs(c - v) > 1e-6:
                clamped.append(i)
            out.append(c)
        return out, clamped

    def __call__(self, sim7, dt: float) -> Tick:
        if not self.last:
            raise RuntimeError("CommandLayer.reset(current pose) first")
        if not all(math.isfinite(float(v)) for v in sim7):
            raise ValueError(f"non-finite sim command {sim7}")
        want, clamped = self.desired(sim7)
        target, slewed = [], []
        for i, (w, p, sp) in enumerate(zip(want, self.last, self.limits.speed_deg_s)):
            step = sp * dt
            v = p + min(step, max(-step, w - p))
            if abs(v - w) > 1e-6:
                slewed.append(i)
            target.append(v)
        problem = None
        if self.guard is not None:
            problem = self.guard.check(mapping.real_to_sim(target, self.m)[:6],
                                       mapping.real_to_sim(self.last, self.m)[:6])
            if problem:
                target = list(self.last)          # hold; caller decides whether to stop
        self.last = target
        return Tick(target, clamped, slewed, problem)

    def reached(self, sim7, tol_deg=0.5) -> bool:
        want, _ = self.desired(sim7)
        return all(abs(w - p) <= tol_deg for w, p in zip(want, self.last))

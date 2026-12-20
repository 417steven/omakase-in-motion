"""Real Cello angles <-> omakase sim joint values.

Real side: calibrated servo angle in degrees (raw monitor angle minus the whole-turn
offset resolved by hardware-checks/relative_arm_follow.resolve_turn_offsets).
Sim side: omakase-in-motion LeRobot units: Motor_0..5 in degrees (= URDF joint1..6
in degrees), gripper 0 (open, 52 mm gap) .. 100 (closed).

Current values are the HYPOTHESIS from the vendor ROS2 driver
(servodevelop/fashionstar-starai-arm-ros2, robo_driver.py):
    joint_rad = servo_deg * pi / 180            (servo id i -> joint{i+1}, no offset)
    finger_m  = (servo_deg - 100) / 100 * 0.032 (servo 6 -> joint7_left, -0.025..0 m)
Step 1 (joint mapping) replaces these numbers with measured ones.
"""
from __future__ import annotations

import json
from pathlib import Path

GRIP_TRAVEL = 0.025  # m per finger in sim (joint7_left range -0.025..0)

DEFAULT = {
    "source": "vendor ROS2 driver hypothesis (unverified)",
    # sim_deg = sign * real_deg + offset_deg
    "sign": [1, 1, 1, 1, 1, 1],
    "offset_deg": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    # finger travel (m, <= 0) = (real_deg - grip_open_deg) * grip_m_per_deg
    "grip_open_deg": 100.0,
    "grip_m_per_deg": 0.032 / 100,
}

MAPPING_PATH = Path(__file__).resolve().parent / "mapping.json"

# Mirrored setup (2026-12-19): the real scene is the sim scene mirrored about the world xz plane
# (belt runs -y, front camera at y = +320 mm, images flipped left-right). The Cello is exactly
# mirror-symmetric (checked with omakase FK: negating joints 1, 4, 6 maps the tcp to its mirror
# image), so sim joints of the mirrored world = real joints with those three negated.
MIRROR_SIGN = [-1, 1, 1, -1, 1, -1]


def mirrored(m: dict | None = None) -> dict:
    """the mapping with mirroring on; use it only for sim policies (rule C, D/E), never for
    tools that compute targets in real-world coordinates (goto_marker, grasp_static)"""
    return {**(m or load()), "mirror": True}


def _k(m: dict) -> list[int]:
    return MIRROR_SIGN if m.get("mirror") else [1] * 6


def mirror_point(p):
    """world point (x, y, z) <-> its mirror image; same in both directions"""
    return [p[0], -p[1], *p[2:]]


def load(path: Path | None = None) -> dict:
    path = path or MAPPING_PATH
    if path.exists():
        return {**DEFAULT, **json.loads(path.read_text(encoding="utf-8"))}
    return dict(DEFAULT)


def real_to_sim(real7: list[float], m: dict | None = None) -> list[float]:
    """7 real calibrated degrees -> 6 sim joint degrees + sim gripper 0..100 (unclipped)."""
    m = m or load()
    arm = [k * (s * r + o) for k, s, r, o in zip(_k(m), m["sign"], real7[:6], m["offset_deg"])]
    finger_m = (real7[6] - m["grip_open_deg"]) * m["grip_m_per_deg"]
    grip = -finger_m / GRIP_TRAVEL * 100.0
    return arm + [grip]


def sim_to_real(sim7: list[float], m: dict | None = None) -> list[float]:
    m = m or load()
    arm = [(q * k - o) / s for k, s, q, o in zip(_k(m), m["sign"], sim7[:6], m["offset_deg"])]
    finger_m = -sim7[6] / 100.0 * GRIP_TRAVEL
    grip = finger_m / m["grip_m_per_deg"] + m["grip_open_deg"]
    return arm + [grip]

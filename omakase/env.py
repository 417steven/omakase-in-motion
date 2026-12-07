"""Sushi-picking environment around the Cello MuJoCo model.

Interface mirrors the real LeRobot setup:
  action  = 7 numbers  [Motor_0..Motor_5 in degrees, gripper 0..100]   (what Violin sends)
  state   = 7 numbers  same units, the Cello's *actual* positions       (what Cello reads)
  images  = front (fixed) + wrist camera, uint8 HxWx3
gripper.pos: 0 = fully open (52 mm gap), 100 = fully closed.  Bigger number = squeeze harder.

Control at 30 Hz like the real recording loop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .scene import SceneCfg, build_xml

FPS = 30
JOINT_NAMES = [f"Motor_{i}" for i in range(6)] + ["gripper"]
GRIP_TRAVEL = 0.025          # m per finger
GAP_OPEN = 0.0523            # m, finger gap at gripper.pos = 0

# sushi catalogue: half-sizes (rice box), neta, mass, crush force threshold (N)
SUSHI_TYPES = {
    # soft nigiri: pressing harder than ~2 N per side squashes the rice
    "nigiri": dict(rice=(0.024, 0.011, 0.008), neta=(0.027, 0.012, 0.0025), mass=0.025,
                   crush_N=2.0, neta_rgba=(0.98, 0.45, 0.3, 1)),
    # tamago: firmer, slightly wider
    "tamago": dict(rice=(0.022, 0.012, 0.008), neta=(0.025, 0.0125, 0.005), mass=0.030,
                   crush_N=3.0, neta_rgba=(0.98, 0.85, 0.25, 1)),
}
SPEEDS = {"slow": 0.03, "medium": 0.05, "fast": 0.08}   # belt speed m/s (slide p.13: assume 5 cm/s)
START_DIST = {"near": 0.06, "mid": 0.16, "far": 0.30}   # arc distance upstream of pick centre


@dataclass
class EpisodeCfg:
    speed: float = 0.05
    sushi: str = "nigiri"
    yaw: float = 0.0              # sushi yaw on the plate (rad), 0 = long axis along travel
    start_dist: float = 0.16      # m upstream along the track
    max_steps: int = 15 * FPS
    seed: int = 0

    @staticmethod
    def sample(rng: np.random.Generator, speed=None, sushi=None, start=None) -> "EpisodeCfg":
        return EpisodeCfg(
            speed=SPEEDS[speed] if speed else float(rng.choice(list(SPEEDS.values()))),
            sushi=sushi or str(rng.choice(list(SUSHI_TYPES))),
            yaw=float(rng.choice([0.0, math.pi / 4, math.pi / 2]) + rng.normal(0, 0.08)),
            start_dist=(START_DIST[start] if start else float(rng.choice(list(START_DIST.values()))))
            + float(rng.uniform(-0.02, 0.02)),
            seed=int(rng.integers(1 << 31)),
        )


class Track:
    """Belt path (straight or stadium). s = 0 at the pick zone in front of the arm, increasing downstream (+y)."""

    def __init__(self, tc):
        self.shape = getattr(tc, "shape", "stadium")
        if self.shape == "straight":
            self.x0, self.L, self.R = tc.near_x, tc.length, 0.0
            self.P = self.L
        else:
            self.x0, self.L, self.R = tc.near_x, tc.straight_len, tc.radius
            self.P = 2 * self.L + 2 * math.pi * self.R

    def pose(self, s):
        """returns (x, y, heading) at arc length s"""
        if self.shape == "straight":
            # plates that run off the far end re-appear at the near end
            return self.x0, (s + self.L / 2) % self.L - self.L / 2, math.pi / 2
        L, R, x0 = self.L, self.R, self.x0
        s = (s + L / 2) % self.P  # now 0 at start of near straight (y=-L/2)
        if s < L:
            return x0, -L / 2 + s, math.pi / 2
        s -= L
        if s < math.pi * R:
            a = s / R
            cx, cy = x0 + R, L / 2
            return cx - R * math.cos(a), cy + R * math.sin(a), math.pi / 2 - a
        s -= math.pi * R
        if s < L:
            return x0 + 2 * R, L / 2 - s, -math.pi / 2
        s -= L
        a = s / R
        cx, cy = x0 + R, -L / 2
        return cx + R * math.cos(a), cy - R * math.sin(a), -math.pi / 2 - a


def gripper_pos_to_ctrl(g):
    return -GRIP_TRAVEL * np.clip(g, 0, 100) / 100.0


def gripper_q_to_pos(q):
    return -q / GRIP_TRAVEL * 100.0


def gap_to_gripper_pos(gap):
    return (GAP_OPEN - gap) / (2 * GRIP_TRAVEL) * 100.0


class SushiEnv:
    def __init__(self, scene: SceneCfg | None = None, render=True, cameras=("front", "wrist")):
        self.scene = scene or SceneCfg(timestep=1 / 600)
        self.model = mujoco.MjModel.from_xml_string(build_xml(self.scene))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.n_sub = int(round(1 / FPS / m.opt.timestep))
        self.track = Track(self.scene.track)
        self.arm_qadr = np.array([m.joint(f"joint{i}").qposadr[0] for i in range(1, 7)])
        self.arm_dadr = np.array([m.joint(f"joint{i}").dofadr[0] for i in range(1, 7)])
        self.grip_qadr = m.joint("joint7_left").qposadr[0]
        self.gripr_qadr = m.joint("joint7_right").qposadr[0]
        self.plate_q = [(m.joint(f"plate{i}_x").qposadr[0], m.joint(f"plate{i}_y").qposadr[0])
                        for i in range(self.scene.track.n_plates)]
        self.plate_d = [(m.joint(f"plate{i}_x").dofadr[0], m.joint(f"plate{i}_y").dofadr[0])
                        for i in range(self.scene.track.n_plates)]
        self.sushi_qadr = m.joint("sushi_free").qposadr[0]
        self.sushi_dadr = m.joint("sushi_free").dofadr[0]
        self.sushi_body = m.body("sushi").id
        self.g_rice, self.g_neta = m.geom("rice").id, m.geom("neta").id
        self.g_pads = {m.geom("pad_left").id, m.geom("pad_right").id}
        self.g_place = m.geom("place_plate").id
        self.tcp = m.site("tcp").id
        self.cameras = cameras
        self.renderer = mujoco.Renderer(m, self.scene.img_h, self.scene.img_w) if render else None
        self._orig = dict(rice=m.geom_size[self.g_rice].copy(), neta=m.geom_size[self.g_neta].copy())
        self.home_q = np.deg2rad([0, 7, 23, 0, 60, 40])   # hover pose, refined by expert IK
        self.cfg = EpisodeCfg()
        self.dr = None          # optional omakase.randomize.DomainRandomizer

    # ------------------------------------------------------------------ helpers
    def _belt(self, t):
        """Belt travel s(t) and speed v(t). DR v2 may scale the speed and add a slow wobble
        v(t) = v0 * (1 + a sin(w t + phi))."""
        v0 = self.cfg.speed * getattr(self, "speed_scale", 1.0)
        a, w, phi = getattr(self, "speed_jit", (0.0, 1.0, 0.0))
        s = self.s0 + v0 * t - (v0 * a / w) * (math.cos(w * t + phi) - math.cos(phi))
        return s, v0 * (1 + a * math.sin(w * t + phi))

    def _set_plates(self, t):
        d, tc = self.data, self.scene.track
        spacing = self.track.P / tc.n_plates
        s0, v = self._belt(t)
        for i, ((qx, qy), (dx, dy)) in enumerate(zip(self.plate_q, self.plate_d)):
            s = s0 + i * spacing
            x, y, h = self.track.pose(s)
            d.qpos[qx], d.qpos[qy] = x - tc.near_x, y   # body default pos x = near_x
            d.qvel[dx], d.qvel[dy] = v * math.cos(h), v * math.sin(h)

    def target_plate_xy(self, t=None):
        t = self.data.time if t is None else t
        x, y, h = self.track.pose(self._belt(t)[0])
        return np.array([x, y]), h

    def sushi_pose(self):
        q = self.data.qpos[self.sushi_qadr:self.sushi_qadr + 7]
        return q[:3].copy(), q[3:].copy()

    def sushi_yaw(self):
        w, x, y, z = self.sushi_pose()[1]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def sushi_vel(self):
        return self.data.qvel[self.sushi_dadr:self.sushi_dadr + 3].copy()

    def joint_state(self):
        """Cello actual positions in LeRobot units (deg, gripper 0..100)."""
        q = self.data.qpos
        return np.concatenate([np.rad2deg(q[self.arm_qadr]), [gripper_q_to_pos(q[self.grip_qadr])]]).astype(np.float32)

    def motor_effort(self):
        """Proxy for motor current: actuator forces (Nm / N). Variant C of Beyond Implicit Force."""
        return self.data.actuator_force[:7].astype(np.float32).copy()

    def pad_forces(self):
        """Normal contact force between each finger pad and the sushi (N)."""
        m, d = self.model, self.data
        f = np.zeros(2)
        sushi_geoms = (self.g_rice, self.g_neta)
        c6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if (g1 in self.g_pads and g2 in sushi_geoms) or (g2 in self.g_pads and g1 in sushi_geoms):
                mujoco.mj_contactForce(m, d, i, c6)
                pad = g1 if g1 in self.g_pads else g2
                f[0 if m.geom(pad).name == "pad_left" else 1] += abs(c6[0])
        return f

    # ------------------------------------------------------------------ api
    def reset(self, cfg: EpisodeCfg | None = None):
        self.cfg = cfg or EpisodeCfg()
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        sp = SUSHI_TYPES[self.cfg.sushi]
        m.geom_size[self.g_rice] = sp["rice"]
        m.geom_size[self.g_neta] = sp["neta"]
        m.geom_pos[self.g_neta][2] = sp["rice"][2] + sp["neta"][2]
        m.geom_rgba[self.g_rice] = (0.97, 0.97, 0.93, 1)
        m.geom_rgba[self.g_neta] = sp["neta_rgba"]
        m.body_mass[self.sushi_body] = sp["mass"]
        # DR v2 knobs (defaults = off; the randomizer may set them)
        self.speed_scale, self.speed_jit, self.act_delay = 1.0, (0.0, 1.0, 0.0), 0
        self.img_noise = None; self.tracker_noise = None
        self.dr_info = self.dr.apply(self, np.random.default_rng(self.cfg.seed + 7)) if self.dr is not None else {}
        mujoco.mj_setConst(m, d)
        self.s0 = -self.cfg.start_dist
        self._set_plates(0.0)
        # robot at home, gripper open
        d.qpos[self.arm_qadr] = self.home_q
        d.ctrl[:6] = self.home_q
        d.ctrl[6] = 0.0
        # sushi on target plate
        (px, py), h = self.target_plate_xy(0.0)
        yaw = h - math.pi / 2 + self.cfg.yaw   # yaw relative to travel direction
        zc = self.scene.track.height + 0.008 + sp["rice"][2] + 0.001
        d.qpos[self.sushi_qadr:self.sushi_qadr + 3] = (px, py, zc)
        d.qpos[self.sushi_qadr + 3:self.sushi_qadr + 7] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        mujoco.mj_forward(m, d)
        # let it settle while moving with the plate
        for _ in range(60):
            self._set_plates(d.time)
            mujoco.mj_step(m, d)
        d.time = 0.0
        self._aq = [np.concatenate([np.rad2deg(self.home_q), [0.0]])] * self.act_delay   # control latency
        self.t_step = 0
        self.crushed = False
        self.peak_force = 0.0
        self.max_lift = 0.0
        self.force_hist = []
        self.info = {}
        return self.observe()

    def step(self, action):
        a = np.asarray(action, np.float64)
        if self.act_delay > 0:            # the command reaches the motors act_delay steps later
            self._aq.append(a)
            a = self._aq.pop(0)
        d = self.data
        d.ctrl[:6] = np.deg2rad(a[:6])
        d.ctrl[6] = gripper_pos_to_ctrl(a[6])
        fmax = 0.0
        for _ in range(self.n_sub):
            self._set_plates(d.time)
            mujoco.mj_step(self.model, d)
            f = self.pad_forces().min()   # squeeze = force both fingers agree on
            fmax = max(fmax, f)
        self.t_step += 1
        self.force_hist.append(fmax)
        self.peak_force = max(self.peak_force, fmax)
        sp = SUSHI_TYPES[self.cfg.sushi]
        if not self.crushed and fmax > sp["crush_N"]:
            self.crushed = True
            self._squash_visual()
        p, _ = self.sushi_pose()
        self.max_lift = max(self.max_lift, p[2] - self.scene.track.height)
        done = self.t_step >= self.cfg.max_steps
        return self.observe(), done

    def _squash_visual(self):
        m = self.model
        m.geom_rgba[self.g_rice] = (0.75, 0.7, 0.6, 1)
        m.geom_rgba[self.g_neta] = (0.55, 0.2, 0.15, 1)

    def observe(self, render=True):
        obs = {
            "state": self.joint_state(),
            "effort": self.motor_effort(),
            "grip_force": float(self.force_hist[-1]) if getattr(self, "force_hist", None) else 0.0,
        }
        if render and self.renderer is not None:
            for c in self.cameras:
                self.renderer.update_scene(self.data, c)
                obs[c] = self.renderer.render().copy()
                if self.img_noise is not None:
                    obs[c] = self.img_noise.apply(obs[c], c)
        return obs

    def render(self, camera="overview", h=None, w=None):
        r = self.renderer
        if h and (h, w) != (r.height, r.width):
            r = mujoco.Renderer(self.model, h, w)
        r.update_scene(self.data, camera)
        return r.render().copy()

    # ------------------------------------------------------------------ evaluation
    def evaluate(self):
        """Outcome of the episode so far (slide p.24: picked, not dropped, not crushed)."""
        p, _ = self.sushi_pose()
        place = self.model.geom_pos[self.g_place]
        on_place = (np.linalg.norm(p[:2] - place[:2]) < 0.05) and (p[2] < 0.04)
        lifted = self.max_lift > 0.04
        dropped = lifted and not on_place and p[2] < self.scene.track.height + 0.02 and not self._in_gripper()
        r = dict(
            success=bool(on_place and not self.crushed),
            placed=bool(on_place),
            crushed=bool(self.crushed),
            lifted=bool(lifted),
            dropped=bool(dropped),
            missed=bool(not lifted),
            peak_grip_N=float(self.peak_force),
        )
        return r

    def _in_gripper(self):
        return self.pad_forces().min() > 0.05

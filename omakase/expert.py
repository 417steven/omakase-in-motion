"""Scripted 'human teleoperator' that plays the role of Violin.

It sees privileged sushi pose (the human sees it with their eyes), plans in Cartesian
space, solves IK to joint targets and emits actions in LeRobot units.  Human-like
variation: reaction delay, OU-noise on the hand position, per-episode squeeze depth,
per-episode tracking duration, max hand speed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from .env import FPS, GRIP_TRAVEL, SUSHI_TYPES, SushiEnv, gap_to_gripper_pos


def _quat_from_R(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


class IK:
    def __init__(self, env: SushiEnv):
        self.m = env.model
        self.d = mujoco.MjData(self.m)
        self.env = env
        self.lo = self.m.jnt_range[[self.m.joint(f"joint{i}").id for i in range(1, 7)], 0]
        self.hi = self.m.jnt_range[[self.m.joint(f"joint{i}").id for i in range(1, 7)], 1]

    def fk(self, q):
        self.d.qpos[self.env.arm_qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.env.tcp].copy(), self.d.site_xmat[self.env.tcp].reshape(3, 3).copy()

    def solve(self, q0, pos, R, iters=30, w_rot=0.25, lam=1e-3):
        q = np.array(q0, float)
        qd = _quat_from_R(R)
        jp = np.zeros((3, self.m.nv)); jr = np.zeros((3, self.m.nv))
        cols = self.env.arm_dadr
        for _ in range(iters):
            p, Rc = self.fk(q)
            ep = pos - p
            qc = _quat_from_R(Rc)
            er = np.zeros(3)
            mujoco.mju_subQuat(er, qd, qc)
            er = Rc @ er   # local -> world
            if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < 2e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.env.tcp)
            J = np.vstack([jp[:, cols], w_rot * jr[:, cols]])
            e = np.concatenate([ep, w_rot * er])
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        return q, np.linalg.norm(pos - self.fk(q)[0])


def grasp_R(yaw_close):
    """Gripper pointing down; finger closing axis (link6 x) along world angle yaw_close."""
    x = np.array([math.cos(yaw_close), math.sin(yaw_close), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


@dataclass
class Style:
    """Per-demonstration 'operator style'."""
    squeeze_mm: float = 2.5      # extra finger travel beyond contact (per finger)
    reaction_s: float = 0.25
    track_s: float = 0.5         # time following the sushi before closing completes
    hand_speed: float = 0.25     # m/s max
    noise_mm: float = 1.5
    close_s: float = 0.35

    @staticmethod
    def sample(rng, sushi):
        crush = SUSHI_TYPES[sushi]["crush_N"]
        # target 35%..70% of the crush force (kp 400 N/m -> mm = N / 0.4)
        f = rng.uniform(0.35, 0.7) * crush
        return Style(squeeze_mm=f / 0.4, reaction_s=rng.uniform(0.1, 0.4), track_s=rng.uniform(0.4, 0.7),
                     hand_speed=rng.uniform(0.18, 0.3), noise_mm=rng.uniform(0.5, 2.0),
                     close_s=rng.uniform(0.25, 0.45))


class ScriptedExpert:
    HOVER = 0.075     # m above belt surface while waiting/aligning
    LIFT = 0.11

    def __init__(self, env: SushiEnv, style: Style | None = None, rng=None):
        self.env = env
        self.ik = IK(env)
        self.rng = rng or np.random.default_rng(0)
        self.style = style or Style()
        tc = env.scene.track
        self.belt_z = tc.height + 0.008       # plate top
        self.home_pos = np.array([tc.near_x - 0.03, -0.03, tc.height + 0.10])
        self.q_cmd = None

    def home_q(self):
        q, err = self.ik.solve(np.deg2rad([0, 7, 23, 0, 60, 40]), self.home_pos, grasp_R(-math.pi / 4), iters=300)
        assert err < 1e-3, err
        return q

    def reset(self):
        e = self.env
        self.phase = "wait"
        self.t_phase = 0.0
        self.q_cmd = e.data.qpos[e.arm_qadr].copy()
        self.hand = self.ik.fk(self.q_cmd)[0]
        self.hand_yaw = -math.pi / 4
        self.grip = 0.0
        self.noise = np.zeros(3)
        self.seen_t = None
        sp = SUSHI_TYPES[e.cfg.sushi]
        # gripper width at contact = widest part across the closing direction (neta)
        width = 2 * max(sp["rice"][1], sp["neta"][1])
        self.g_contact = gap_to_gripper_pos(width)
        self.g_target = self.g_contact + self.style.squeeze_mm / (GRIP_TRAVEL * 1000) * 100
        # pad centre height above the plate: pad bottom 2 mm above plate (pad half-height 10 mm)
        self.grasp_h = 0.012

    # ---------------------------------------------------------------- helpers
    def _sushi(self):
        e = self.env
        p, _ = e.sushi_pose()
        v = e.sushi_vel()
        return p, v, e.sushi_yaw()

    def _close_yaw(self, sushi_yaw):
        # close across the short axis: sushi local y.  Choose of the two equivalent
        # directions the one closest to the current hand yaw (wrist rotation limits).
        # Cello wrist: joint6 ~= 87deg + yaw, limit +-130deg -> keep yaw near -45deg
        c = math.remainder(sushi_yaw + math.pi / 2, 2 * math.pi)
        cands = [c - 2 * math.pi, c - math.pi, c, c + math.pi, c + 2 * math.pi]
        return min(cands, key=lambda a: abs(a + math.pi / 4))

    def _move(self, target, speed, dt):
        d = target - self.hand
        n = np.linalg.norm(d)
        step = speed * dt
        self.hand = target.copy() if n <= step else self.hand + d / n * step

    # ---------------------------------------------------------------- main
    def act(self):
        e, st, dt = self.env, self.style, 1.0 / FPS
        t = e.data.time
        p, v, syaw = self._sushi()
        plate_xy, h = e.target_plate_xy()
        vbel = e._belt(t)[1] if hasattr(e, "_belt") else e.cfg.speed
        vb = np.array([vbel * math.cos(h), vbel * math.sin(h), 0.0])
        if self.phase in ("wait", "approach"):
            self.off = p[:2] - plate_xy
            self.syaw_lock = syaw
        else:
            p = p.copy(); p[:2] = plate_xy + self.off; v = vb; syaw = self.syaw_lock
        self.t_phase += dt
        tc = e.scene.track
        # anticipate where it will be (human leads moving targets a little, more with a laggy robot)
        lead = v * (0.12 + getattr(e, "act_delay", 0) / FPS)
        sushi_top = p[2]

        if self.phase == "wait":
            target = self.home_pos
            # operator notices the sushi once it is on the near straight, in front of the arm
            if abs(p[0] - tc.near_x) < 0.01 and p[1] > -0.10:
                if self.seen_t is None:
                    self.seen_t = t
                if t - self.seen_t > st.reaction_s:
                    self._goto("approach")
            self._move(target, st.hand_speed, dt)
        elif self.phase == "approach":
            target = np.array([p[0] + lead[0], p[1] + lead[1], self.belt_z + self.HOVER])
            self.hand_yaw += np.clip(math.remainder(self._close_yaw(syaw) - self.hand_yaw, 2 * math.pi), -0.1, 0.1)
            self._move(target, st.hand_speed + np.linalg.norm(v), dt)
            if np.linalg.norm(self.hand[:2] - target[:2]) < 0.004 and abs(
                    math.remainder(self._close_yaw(syaw) - self.hand_yaw, 2 * math.pi)) < 0.05:
                self._goto("descend")
        elif self.phase == "descend":
            gz = self.belt_z + self.grasp_h
            lag = v * getattr(e, "act_delay", 0) / FPS     # compensate control latency
            target = np.array([p[0] + lag[0], p[1] + lag[1], gz])
            self.hand_yaw += np.clip(math.remainder(self._close_yaw(syaw) - self.hand_yaw, 2 * math.pi), -0.05, 0.05)
            self._move(target, 0.12 + np.linalg.norm(v), dt)
            if abs(self.hand[2] - gz) < 0.002:
                self._goto("close")
        elif self.phase == "close":
            lag = v * getattr(e, "act_delay", 0) / FPS
            target = np.array([p[0] + lag[0], p[1] + lag[1], self.hand[2]])
            self._move(target, 0.1 + np.linalg.norm(v), dt)
            k = min(1.0, self.t_phase / st.close_s)
            self.grip = self.g_contact * 0.8 * min(1, 2 * k) + (self.g_target - 0.8 * self.g_contact) * max(0.0, 2 * k - 1)
            if self.t_phase > max(st.close_s, st.track_s):
                self.grip = self.g_target
                self.v_lift = v.copy()
                self._goto("lift")
        elif self.phase == "lift":
            # keep drifting with the belt while lifting so the sushi is not dragged
            decay = max(0.0, 1 - self.t_phase / 0.4)
            target = self.hand + self.v_lift * decay * dt
            target[2] = self.belt_z + self.LIFT
            self._move(target, 0.15, dt)
            if self.hand[2] > self.belt_z + self.LIFT - 0.003:
                self._goto("transfer")
        elif self.phase == "transfer":
            px, py = e.model.geom_pos[e.g_place][:2]
            target = np.array([px, py, self.belt_z + self.LIFT])
            self._move(target, st.hand_speed, dt)
            if np.linalg.norm(self.hand - target) < 0.003:
                self._goto("lower")
        elif self.phase == "lower":
            px, py = e.model.geom_pos[e.g_place][:2]
            target = np.array([px, py, 0.008 + self.grasp_h + 0.004])
            self._move(target, 0.1, dt)
            if np.linalg.norm(self.hand - target) < 0.002:
                self._goto("release")
        elif self.phase == "release":
            self.grip = max(0.0, self.grip - 100 * dt / 0.3)
            if self.t_phase > 0.4:
                self._goto("retreat")
        elif self.phase == "retreat":
            target = self.hand.copy(); target[2] = self.belt_z + self.LIFT
            self._move(target, 0.15, dt)
            if self.t_phase > 0.8:
                self._goto("done")
        elif self.phase == "done":
            self._move(self.home_pos, st.hand_speed, dt)

        # OU noise: operator's hand isn't perfectly steady
        a = math.exp(-dt / 0.3)
        self.noise = a * self.noise + math.sqrt(1 - a * a) * self.rng.normal(0, st.noise_mm * 1e-3, 3)
        cmd_pos = self.hand + self.noise * (0.3 if self.phase in ("close", "lift") else 1.0)
        self.last_cmd_pos, self.last_yaw = cmd_pos.copy(), self.hand_yaw
        self.q_cmd, _ = self.ik.solve(self.q_cmd, cmd_pos, grasp_R(self.hand_yaw), iters=15)
        return np.concatenate([np.rad2deg(self.q_cmd), [self.grip]]).astype(np.float32)

    def _goto(self, ph):
        self.phase = ph
        self.t_phase = 0.0

    @property
    def finished(self):
        return self.phase == "done" and self.t_phase > 0.5

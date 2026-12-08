"""Scripted grasp controllers for the fragile sushi (plan W4 + W5 groups A, B, C and the teacher).

One controller (GraspController) does the parts that are the same for every group:
computed tracking (NoisyTracker), approach, the start gate (relative error < 2 mm for 0.3 s),
lift, move to the drop-off plate, release ~5 mm above it. Only the "when to stop closing"
decision changes between groups and is a Strategy:

  FixedOpening(w, v)   groups A (no pad) / B (pad): close at v to opening w, then lift
  ForceRule(F, v)      group C: close at v until the camera-read pad force reaches F
  Teacher(v, frac)     demos for D / F: sees the true width and break_ratio, stops at
                       compression = frac * break_ratio * width (privileged; plan W5)

Gripper speeds are speeds of the OPENING (both fingers together), in m/s. The closing goes:
pre-close to (camera width + preclose_margin) while still above the sushi, fast close to
(camera width + slow_margin) once the gate is passed, then the strategy at its own speed.
"""
from __future__ import annotations

import math

import numpy as np

from .env import FPS
from .expert import IK, grasp_R
from .fragile import F_TOUCH, SUSHI_H, FragileSushiEnv, NoisyTracker, PadSensor


class Strategy:
    name = "base"
    v = 0.003

    def reset(self, ctl):
        pass

    def update(self, ctl, dt) -> bool:
        """Move ctl.gap_cmd; return True when the opening is final ('stop')."""
        raise NotImplementedError

    def describe(self):
        return {}


class FixedOpening(Strategy):
    """Groups A / B: close at v to the opening w (m).

    rel=True: w is relative to the width the camera measured (w_abs = width_cam + w). This is
    how the hard-sushi expert closes (contact width minus 2 x 1.75..3.5 mm, mean -5.25 mm),
    i.e. the plan's "照硬物的夾法直接用"."""
    name = "fixed"

    def __init__(self, w, v=0.003, rel=False):
        self.w0, self.v, self.rel = w, v, rel
        self.w = w

    def reset(self, c):
        self.w = c.width_cam + self.w0 if self.rel else self.w0

    def update(self, c, dt):
        c.gap_cmd = max(self.w, c.gap_cmd - self.v * dt)
        return c.gap_cmd <= self.w + 1e-9

    def describe(self):
        d = dict(w_mm=round(1000 * self.w, 2), v_mm_s=round(1000 * self.v, 2))
        if self.rel:
            d["w_rel_mm"] = round(1000 * self.w0, 2)
        return d


class ForceRule(Strategy):
    """Group C: close at v until the pad force estimate reaches F (N)."""
    name = "force"

    def __init__(self, F, v=0.003, gap_min=0.003):
        self.F, self.v, self.gap_min = F, v, gap_min

    def update(self, c, dt):
        if c.pad.force_est >= self.F:
            return True
        c.gap_cmd = max(self.gap_min, c.gap_cmd - self.v * dt)
        return c.gap_cmd <= self.gap_min

    def describe(self):
        return dict(F_N=self.F, v_mm_s=round(1000 * self.v, 2))


class Teacher(Strategy):
    """Privileged demonstrator (plan W5 '老師'): close until the true compression reaches
    frac * break_ratio * width.

    The plan says 3 mm/s. Decided 2026-11-30 to use 10 mm/s: with the plan's +-5 % tracking speed
    error, 3 mm/s keeps the sushi hidden long enough that 12 % of episodes are pushed > 5 mm,
    so the teacher was no longer an upper bound (group C at 10 mm/s scored 96 %)."""
    name = "teacher"

    def __init__(self, v=0.010, frac=0.6, gap_min=0.003):
        self.v, self.frac, self.gap_min = v, frac, gap_min

    def update(self, c, dt):
        e = c.env
        if e.sushi_comp >= self.frac * e.fp.break_comp:
            return True
        c.gap_cmd = max(self.gap_min, c.gap_cmd - self.v * dt)
        return c.gap_cmd <= self.gap_min

    def describe(self):
        return dict(v_mm_s=round(1000 * self.v, 2), frac=self.frac)


class Oracle(Strategy):
    """Privileged upper bound (2026-12-08): close at v until the TRUE contact force on both pads
    reaches F (no sensor delay / noise). The controller also gets perfect tracking, no aim error
    and the true width (GraspController checks `privileged`). Demonstrator for D / E / F."""
    name = "oracle"
    privileged = True

    def __init__(self, F=0.5, v=0.010, gap_min=0.003):
        self.F, self.v, self.gap_min = F, v, gap_min

    def update(self, c, dt):
        if float(np.min(c.env.pad_forces())) >= self.F:
            return True
        c.gap_cmd = max(self.gap_min, c.gap_cmd - self.v * dt)
        return c.gap_cmd <= self.gap_min

    def describe(self):
        return dict(F_N=self.F, v_mm_s=round(1000 * self.v, 2), privileged=True)


class ForceGuard:
    """Group C's stop rule wrapped around a learned policy's gripper command (D / F "force-rule" runs).

    Added 2026-12-01: D and F trained on the Teacher scored 0 % on every tightness. The Teacher stops
    at a gripper command that depends on the true break threshold (about 84 for t = 0.3, 100 for
    t = 0.7), which the policy cannot see, so it closes to the stiff-sushi depth and crushes the soft
    ones. With this guard the policy still moves the arm and decides when to close and when to open;
    the guard only limits HOW FAR and HOW FAST it closes, exactly like ForceRule:
      free     up to the opening (camera width + slow_margin)
      slow     past that, at most v (m/s of opening)
      hold     no further once the camera-read pad force reaches F (N), until the end of the episode
    so D vs F then differ only in the tracking (plan main question 1).
    Call reset() after env.reset() and pad.reset(), then guard(cmd) once per step after pad.update()."""

    def __init__(self, env: FragileSushiEnv, pad: PadSensor, F=0.5, v=0.010, slow_margin=0.002, gap_min=0.003):
        self.env, self.pad = env, pad
        self.F, self.v, self.slow_margin, self.gap_min = F, v, slow_margin, gap_min

    def reset(self):
        e = self.env
        self.width_cam = e.fp.width + e.fp.width_err            # what the camera says the width is
        self.free_cap = e.gap_to_pos(self.width_cam + self.slow_margin)
        self.cap = self.free_cap
        self.max_pos = e.gap_to_pos(self.gap_min)
        self.rate = self.v / FPS * 100.0 / (2 * 0.025)         # gripper.pos units per control step
        self.mode, self.prev = "free", 0.0
        self.slow_t = self.hold_t = self.hold_pos = None
        self.n_capped = 0

    def __call__(self, cmd: float) -> float:
        e = self.env
        if self.mode == "free" and cmd > self.cap:
            self.mode, self.slow_t = "slow", e.data.time
        if self.mode == "slow":
            if self.pad.force_est >= self.F:
                self.mode, self.hold_t, self.hold_pos = "hold", e.data.time, self.prev
                self.cap = self.prev
            else:
                # at most `rate` past what was applied last step. (Fixed 2026-12-01: this used to keep
                # the highest cap reached, so after closing on nothing and reopening, the next close
                # had no speed limit and could crush the sushi before the delayed force reading.)
                self.cap = min(self.max_pos, max(self.free_cap, self.prev + self.rate))
        out = min(float(cmd), self.cap)
        self.n_capped += out < cmd - 1e-6
        self.prev = out
        return out

    def describe(self):
        return dict(rule_F_N=self.F, rule_v_mm_s=round(1000 * self.v, 2), rule_mode=self.mode,
                    rule_hold_pos=None if self.hold_pos is None else round(self.hold_pos, 2),
                    rule_hold_s=None if self.hold_t is None else round(self.hold_t, 2),
                    rule_capped_steps=int(self.n_capped))


class GraspController:
    HOVER = 0.075          # m above the plate while approaching
    LIFT = 0.11
    GRASP_H = 0.012        # pad centre above the plate top (pad 20 mm tall, bottom 2 mm above the plate)
    PREGRASP_UP = 0.026    # align height above GRASP_H: pad bottoms 8 mm over a 20 mm sushi

    def __init__(self, env: FragileSushiEnv, strategy: Strategy, tracker: NoisyTracker | None = None,
                 pad: PadSensor | None = None, gate_err=0.002, gate_s=0.3, gate_timeout_s=2.0,
                 trigger_y=-0.25, tau_ff=0.04, preclose_margin=0.014, slow_margin=0.002,
                 fast_v=0.02, settle_s=0.15, hand_speed=0.25):
        self.env, self.strategy = env, strategy
        self.ik = IK(env)
        self.privileged = bool(getattr(strategy, "privileged", False))
        if tracker is None and self.privileged:          # perfect, never-occluded tracking
            tracker = NoisyTracker(env, sigma_m=0.0, yaw_sigma=0.0, occlude=False)
        self.tracker = tracker or NoisyTracker(env)
        self.pad = pad or PadSensor()
        self.gate_err, self.gate_n, self.gate_timeout = gate_err, int(round(gate_s * FPS)), gate_timeout_s
        self.trigger_y, self.tau_ff = trigger_y, tau_ff
        self.preclose_margin, self.slow_margin, self.fast_v = preclose_margin, slow_margin, fast_v
        self.settle_s, self.hand_speed = settle_s, hand_speed
        tc = env.scene.track
        self.belt_z = tc.height + 0.008
        self.home_pos = np.array([tc.near_x - 0.03, -0.03, tc.height + 0.10])

    def home_q(self):
        q, err = self.ik.solve(np.deg2rad([0, 7, 23, 0, 60, 40]), self.home_pos, grasp_R(-math.pi / 4), iters=300)
        assert err < 1e-3, err
        return q

    def reset(self, rng):
        e = self.env
        self.rng = rng
        self.tracker.reset(np.random.default_rng(rng.integers(1 << 31)))
        self.pad.reset(np.random.default_rng(rng.integers(1 << 31)))
        self.phase, self.t_phase = "wait", 0.0
        self.q_cmd = e.data.qpos[e.arm_qadr].copy()
        self.hand = self.ik.fk(self.q_cmd)[0]
        self.hand_yaw = -math.pi / 4
        self.gap_cmd = e.gap0
        self.width_cam = e.fp.width + (0.0 if self.privileged else e.fp.width_err)   # camera's width
        self.gate_count, self.gate_timeout_hit = 0, False
        self.close_t = self.stop_t = None
        self.close_y = self.stop_y = None          # sushi position along the belt (m, belt end at +L/2)
        self.stop_gap = self.stop_force_est = None
        self.seen_t = None
        self.strategy.reset(self)

    # ---------------------------------------------------------------- helpers
    def _close_yaw(self, sushi_yaw):
        c = math.remainder(sushi_yaw + math.pi / 2, 2 * math.pi)
        cands = [c - 2 * math.pi, c - math.pi, c, c + math.pi, c + 2 * math.pi]
        return min(cands, key=lambda a: abs(a + math.pi / 4))

    def _move(self, target, speed, dt):
        d = target - self.hand
        n = np.linalg.norm(d)
        step = speed * dt
        self.hand = target.copy() if n <= step else self.hand + d / n * step

    def _aim(self, p, v, yaw):
        """Tracking target: tracked sushi + velocity feed-forward + this episode's aim error
        along the closing direction (the controller does not know about the error)."""
        ax = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        return np.array([p[0] + v[0] * self.tau_ff, p[1] + v[1] * self.tau_ff, 0.0]) + ax * (0.0 if self.privileged else self.env.fp.offset)

    def _goto(self, ph):
        self.phase, self.t_phase = ph, 0.0

    # ---------------------------------------------------------------- main
    def act(self):
        e, dt = self.env, 1.0 / FPS
        p = self.tracker.update()
        self.pad.update(float(e.pad_comp().mean()))
        self.t_phase += dt
        tc = e.scene.track
        if p is None:
            p, v, syaw = None, np.zeros(2), 0.0
        else:
            v, syaw = self.tracker.v, self.tracker.yaw
        yaw_c = self._close_yaw(syaw)

        if self.phase == "wait":
            self._move(self.home_pos, self.hand_speed, dt)
            if p is not None and abs(p[0] - tc.near_x) < 0.02 and p[1] > self.trigger_y:
                self.seen_t = self.seen_t if self.seen_t is not None else e.data.time
                if e.data.time - self.seen_t > 0.2:
                    self._goto("approach")
        elif self.phase == "approach":
            aim = self._aim(p, v, yaw_c)
            target = np.array([aim[0] + v[0] * 0.12, aim[1] + v[1] * 0.12, self.belt_z + self.HOVER])
            self.hand_yaw += np.clip(math.remainder(yaw_c - self.hand_yaw, 2 * math.pi), -0.1, 0.1)
            self._move(target, self.hand_speed + np.linalg.norm(v), dt)
            # open only as wide as needed while still above the sushi
            self.gap_cmd = max(self.width_cam + self.preclose_margin, self.gap_cmd - 0.05 * dt)
            if np.linalg.norm(self.hand[:2] - target[:2]) < 0.004 and \
                    abs(math.remainder(yaw_c - self.hand_yaw, 2 * math.pi)) < 0.05:
                self._goto("align")
        elif self.phase == "align":
            # hold just above the sushi (pad bottoms ~8 mm over its top) and wait for the start gate
            # (plan W4): actual TCP within gate_err of the tracked target for gate_s, then go down
            gz = self.belt_z + self.GRASP_H + self.PREGRASP_UP
            aim = self._aim(p, v, self.hand_yaw)
            target = np.array([aim[0], aim[1], gz])
            self.hand_yaw += np.clip(math.remainder(yaw_c - self.hand_yaw, 2 * math.pi), -0.05, 0.05)
            self._move(target, 0.12 + np.linalg.norm(v), dt)
            self.gap_cmd = max(self.width_cam + self.preclose_margin, self.gap_cmd - 0.05 * dt)
            if abs(self.hand[2] - gz) < 0.002:
                tcp = e.data.site_xpos[e.tcp]
                err = np.linalg.norm(tcp[:2] - (target[:2] - np.asarray(v) * self.tau_ff))
                self.gate_count = self.gate_count + 1 if err < self.gate_err else 0
                if self.gate_count >= self.gate_n or self.t_phase > self.gate_timeout:
                    self.gate_timeout_hit = self.gate_count < self.gate_n
                    self._goto("descend")
        elif self.phase == "descend":                                   # straight down, keep tracking
            gz = self.belt_z + self.GRASP_H
            aim = self._aim(p, v, self.hand_yaw)
            self._move(np.array([aim[0], aim[1], gz]), 0.12 + np.linalg.norm(v), dt)
            if abs(self.hand[2] - gz) < 0.001:
                self.close_t = e.data.time
                self.close_y = float(e.sushi_center()[1])
                self._goto("close")
        elif self.phase == "close":
            aim = self._aim(p, v, self.hand_yaw)
            target = np.array([aim[0], aim[1], self.hand[2]])
            self._move(target, 0.1 + np.linalg.norm(v), dt)
            if self.gap_cmd > self.width_cam + self.slow_margin:          # fast part, no contact yet
                self.gap_cmd = max(self.width_cam + self.slow_margin, self.gap_cmd - self.fast_v * dt)
            elif self.strategy.update(self, dt):
                self.stop_t, self.stop_gap = e.data.time, self.gap_cmd
                self.stop_force_est = self.pad.force_est
                self.stop_y = float(e.sushi_center()[1])
                self._goto("settle")
        elif self.phase == "settle":                                     # hold, keep tracking
            aim = self._aim(p, v, self.hand_yaw)
            self._move(np.array([aim[0], aim[1], self.hand[2]]), 0.1 + np.linalg.norm(v), dt)
            if self.t_phase >= self.settle_s:
                self.v_lift = np.array([v[0], v[1], 0.0])
                self._goto("lift")
        elif self.phase == "lift":
            decay = max(0.0, 1 - self.t_phase / 0.4)
            target = self.hand + self.v_lift * decay * dt
            target[2] = self.belt_z + self.LIFT
            self._move(target, 0.15, dt)
            if self.hand[2] > self.belt_z + self.LIFT - 0.003:
                self._goto("transfer")
        elif self.phase == "transfer":
            px, py = e.model.geom_pos[e.g_place][:2]
            target = np.array([px, py, self.belt_z + self.LIFT])
            self._move(target, self.hand_speed, dt)
            if np.linalg.norm(self.hand - target) < 0.003:
                self._goto("lower")
        elif self.phase == "lower":
            # sushi bottom ~5 mm above the drop-off plate (plan section 4)
            px, py = e.model.geom_pos[e.g_place][:2]
            target = np.array([px, py, 0.008 + self.GRASP_H + 0.005])
            self._move(target, 0.08, dt)
            if np.linalg.norm(self.hand - target) < 0.002:
                e.mark_release()
                self._goto("release")
        elif self.phase == "release":
            self.gap_cmd = min(e.gap0, self.gap_cmd + 0.06 * dt)
            if self.t_phase > 0.5:
                self._goto("retreat")
        elif self.phase == "retreat":
            target = self.hand.copy(); target[2] = self.belt_z + self.LIFT
            self._move(target, 0.15, dt)
            if self.t_phase > 0.8:
                self._goto("done")
        elif self.phase == "done":
            self._move(self.home_pos, self.hand_speed, dt)

        self.q_cmd, _ = self.ik.solve(self.q_cmd, self.hand, grasp_R(self.hand_yaw), iters=15)
        return np.concatenate([np.rad2deg(self.q_cmd), [e.gap_to_pos(self.gap_cmd)]]).astype(np.float32)

    @property
    def finished(self):
        return self.phase == "done" and self.t_phase > 0.3

    def summary(self):
        mm = lambda x: None if x is None else round(1000 * x, 3)
        return dict(strategy=self.strategy.name, **self.strategy.describe(),
                    stop_gap_mm=mm(self.stop_gap), stop_force_est_N=None if self.stop_force_est is None
                    else round(self.stop_force_est, 3), gate_timeout=self.gate_timeout_hit,
                    close_s=None if self.close_t is None or self.stop_t is None else round(self.stop_t - self.close_t, 3),
                    close_y_mm=mm(self.close_y), stop_y_mm=mm(self.stop_y), phase_end=self.phase)

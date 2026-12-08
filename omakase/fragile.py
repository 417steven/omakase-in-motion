"""Fragile rice-only sushi, camera-read pad and computed tracking.

Implements W2 (simple version), W3 and W4 of the team plan 《壽司夾取實驗計畫（詳細版）》 on top of
the existing SushiEnv:

  W2  sushi   : 48 x 23 x 20 mm rice block made of two halves joined by a spring across the width
                (scene.py, sushi_model="split"). compression = width - current width, read from the
                joint. It "falls apart" once compression > break_ratio * width; past yield_frac of
                that it keeps a permanent dent (plasticity).
  W3  pad     : compliant pad on each finger (scene.py, pad="spring"); the controller only sees the
                pad compression through PadSensor (delay + noise), force_est = k_pad_nominal * comp.
  W4  tracker : NoisyTracker = true sushi position + noise, constant-velocity least squares, and
                no measurements while the gripper hides the sushi (the estimate is extrapolated,
                so a velocity error turns into drift - the plan's "追蹤累積偏移").

Every number marked GUESS below is an estimate from the plan's parameter table (【估計】/【假設】).
They are dataclass fields so measured values (W0 / W1) only change parameters, not code.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from .env import FPS, EpisodeCfg, SushiEnv
from .scene import SceneCfg

BELT_SPEEDS = (0.05, 0.10, 0.15)      # m/s, plan W6 (0.10 is the instructor's speed)
T_GRID = (0.1, 0.3, 0.5, 0.7, 0.9)    # tightness values used for testing (plan W6)
T_TRAIN = (0.2, 0.8)                  # learned groups only see this range in training
F_TOUCH = 0.02                        # N, a pad "touches" the sushi above this normal force
SUSHI_H = 0.020                       # m, sushi height (plan: 20 mm, GUESS from weight)
SUSHI_L = 0.048                       # m, sushi length (plan: 48 mm, GUESS)
PUSH_LIMIT = 0.005                    # m, sushi pushed this far before both fingers touch = 推裂

FAIL_LABELS = {                       # failure class -> plan's wording (section 4)
    None: "成功", "pushed": "推裂", "crushed": "夾散", "missed": "沒夾到",
    "dropped": "掉了", "place_bad": "放壞", "off_plate": "沒放進盤子",
}


@dataclass
class FragileParams:
    """Per-episode sushi and error parameters (plan W2 'each episode random'). All GUESS."""
    t: float = 0.5                 # tightness 緊實度: 0 loosest .. 1 tightest
    k_whole: float = 1750.0        # N/m, whole-sushi stiffness across the width (plan 0.5-3 N/mm)
    break_ratio: float = 0.175     # falls apart at compression / width > this (plan 10-25 %)
    width: float = 0.023           # m (plan 23 +- 2 mm)
    mass: float = 0.016            # kg (plan 14-19 g)
    offset: float = 0.0            # m, aim error of the gripper centre along the closing axis (+-3 mm)
    mu: float = 0.55               # pad-rice friction (0.3-0.8)
    k_pad: float = 750.0           # N/m per pad, true value (design target 0.5-1 N/mm, nominal +-10 %)
    grip_bias: float = 0.0         # m, gripper opening error (plan test 2: +-0.5 mm)
    width_err: float = 0.0         # m, camera's error on the sushi width (used only for the pre-close)
    vel_err: float = 0.0           # relative error of the tracker's belt-speed estimate (plan 5 %)
    yield_frac: float = 0.5        # GUESS: permanent dent starts at this fraction of the break compression

    @property
    def break_comp(self):
        """compression (m) at which the sushi falls apart"""
        return self.break_ratio * self.width

    @staticmethod
    def sample(rng: np.random.Generator, t=None, t_range=(0.0, 1.0), k_pad_nominal=750.0,
               vel_err=0.05) -> "FragileParams":
        """Plan W2 sampling. Draw order is fixed so the same seed gives the same sushi whatever t is."""
        u = rng.uniform(*t_range)
        t = u if t is None else float(t)
        k_whole = (0.5 + 2.5 * t) * rng.uniform(0.9, 1.1) * 1000.0
        break_ratio = (0.10 + 0.15 * t) * rng.uniform(0.9, 1.1)
        width = (23.0 + rng.uniform(-2, 2)) / 1000.0
        mass = rng.uniform(14, 19) / 1000.0
        offset = rng.uniform(-3, 3) / 1000.0
        mu = rng.uniform(0.3, 0.8)
        k_pad = k_pad_nominal * rng.uniform(0.9, 1.1)
        grip_bias = rng.uniform(-0.5, 0.5) / 1000.0
        width_err = rng.normal(0, 1.0) / 1000.0
        v_err = rng.uniform(-vel_err, vel_err)
        return FragileParams(t=t, k_whole=k_whole, break_ratio=break_ratio, width=width, mass=mass,
                             offset=offset, mu=mu, k_pad=k_pad, grip_bias=grip_bias, width_err=width_err,
                             vel_err=v_err)


def apply_sushi_params(m: mujoco.MjModel, fp: FragileParams):
    """Write one episode's sushi (size, mass, friction, stiffness, damping) into a model that
    contains the split sushi (geoms rice / rice_b, bodies sushi / sushi_b, joint sushi_squeeze).
    Call mujoco.mj_setConst afterwards."""
    g_a, g_b = m.geom("rice").id, m.geom("rice_b").id
    b_a, b_b = m.body("sushi").id, m.body("sushi_b").id
    j = m.joint("sushi_squeeze")
    hw, hx, hz = fp.width / 4, SUSHI_L / 2, SUSHI_H / 2
    for g, sy in ((g_a, -1), (g_b, 1)):
        m.geom_size[g] = (hx, hw, hz)
        m.geom_pos[g] = (0, sy * hw, 0)
        m.geom_friction[g][0] = fp.mu
        m.geom_rgba[g] = (0.97, 0.97, 0.93, 1)
    mh = fp.mass / 2
    inertia = mh / 3 * np.array([hw ** 2 + hz ** 2, hx ** 2 + hz ** 2, hx ** 2 + hw ** 2])
    for b, sy in ((b_a, -1), (b_b, 1)):
        m.body_mass[b] = mh
        m.body_ipos[b] = (0, sy * hw, 0)
        m.body_inertia[b] = inertia
    m.jnt_stiffness[j.id] = fp.k_whole
    m.qpos_spring[j.qposadr[0]] = 0.0
    m.jnt_range[j.id] = (-0.6 * fp.width, 0.0)
    # ~critically damped compression mode so it does not ring when touched
    m.dof_damping[j.dofadr[0]] = 2 * 0.7 * math.sqrt(fp.k_whole * (fp.mass / 4 + m.dof_armature[j.dofadr[0]]))


class PadSensor:
    """Pad compression as a camera would measure it (plan W3): mean of the two pads, plus noise,
    delayed by `delay_steps` control steps. Errors can be switched off for comparison."""

    def __init__(self, noise_m=1e-4, delay_steps=3, k_nominal=750.0):
        self.noise, self.delay, self.k_nominal = noise_m, delay_steps, k_nominal  # GUESS: 0.1 mm, 0.1 s

    def reset(self, rng):
        self.rng = rng
        self.buf = deque([0.0] * (self.delay + 1), maxlen=self.delay + 1)
        self.comp = 0.0

    def update(self, true_comp):
        self.buf.append(float(true_comp))
        self.comp = max(0.0, self.buf[0] + (self.rng.normal(0, self.noise) if self.noise > 0 else 0.0))
        return self.comp

    @property
    def force_est(self):
        return self.k_nominal * self.comp


class NoisyTracker:
    """Computed tracking (plan W4) with the same use as omakase.tracker.SushiTracker:
    p (sushi centre, m), v (belt-plane velocity, m/s), yaw (long axis, rad, modulo pi).

    Measurement = true centre + gaussian noise. While the lowered gripper hides the sushi no
    measurement is taken and the constant-velocity fit is extrapolated with a speed that is off
    by FragileParams.vel_err, so the estimate drifts the longer the gripper takes."""

    def __init__(self, env, sigma_m=0.001, yaw_sigma=math.radians(3), window=30, occlude=True):
        self.env, self.sigma, self.yaw_sigma, self.window, self.occlude = env, sigma_m, yaw_sigma, window, occlude

    def reset(self, rng):
        self.rng = rng
        self.hist = []
        self.yaws = []
        self.p, self.v, self.yaw, self.seen = None, np.zeros(2), 0.0, False
        self.occluded = False

    def _hidden(self):
        """the fingers are down around the sushi (pad bottoms below its top surface)"""
        e = self.env
        tcp = e.data.site_xpos[e.tcp]
        c = e.sushi_center()
        return (np.linalg.norm(tcp[:2] - c[:2]) < 0.03) and (tcp[2] < c[2] + 0.02)

    def update(self):
        e = self.env
        t = e.data.time
        self.occluded = self.occlude and self.seen and self._hidden()
        if not self.occluded:
            c = e.sushi_center() + self.rng.normal(0, self.sigma, 3)
            self.hist.append((t, c))
            self.hist = self.hist[-self.window:]
            # long axis is defined modulo pi: average on the doubled angle
            y2 = 2 * (e.sushi_yaw() + self.rng.normal(0, self.yaw_sigma))
            self.yaws = (self.yaws + [(math.cos(y2), math.sin(y2))])[-self.window:]
            cs = np.mean(self.yaws, 0)
            self.yaw = 0.5 * math.atan2(cs[1], cs[0])
            self.seen = True
        if not self.hist:
            return None
        ts = np.array([h[0] for h in self.hist]); ps = np.array([h[1] for h in self.hist])
        if len(ts) >= 5:
            A = np.stack([ts - ts[-1], np.ones_like(ts)], 1)
            coef = np.linalg.lstsq(A, ps[:, :2], rcond=None)[0]
            v, xy_last = coef[0], coef[1]
            n = np.linalg.norm(v)
            v = v if n < 0.25 else v / n * 0.25
        else:
            v, xy_last = np.zeros(2), ps[-1, :2]
        if self.occluded:                     # extrapolating: the speed estimate is only so good
            v = v * (1 + e.fp.vel_err)
        self.v = v
        self.p = np.array([*(xy_last + v * (t - ts[-1])), np.median(ps[:, 2])])
        return self.p

    # same interface as omakase.tracker.SushiTracker, so encode_action / DecomposedController work
    def base(self):
        """tracking-mode origin for decomposed actions: sushi centre predicted TAU s ahead"""
        from .tracker import TAU
        if self.p is None:
            return None
        b = self.p.copy(); b[:2] += self.v * TAU
        return b

    def features(self, tcp):
        from .tracker import TRACK_FEATS
        if self.p is None:
            return np.zeros(len(TRACK_FEATS), np.float32)
        rel = self.p - tcp
        return np.array([*rel, *self.v, math.cos(2 * self.yaw), math.sin(2 * self.yaw), float(self.seen)],
                        np.float32)


# ---------------------------------------------------------------------------------------------
# Observation for the learned groups D and F (plan W5): identical for both, so the only thing
# that differs between D and F is who does the tracking (the action space).
HIST = 5
FRAGILE_FEATS = ([f"opening_mm_t-{k}" for k in range(HIST)] + [f"pad_comp_mm_t-{k}" for k in range(HIST)]
                 + [f"sushi_width_mm_t-{k}" for k in range(HIST)])


class FragileObs:
    """observation.state for D / F = 7 joints + 8 tracker features + the last 5 steps of
    gripper opening, camera-read pad compression and camera-read sushi width (plan W5 D:
    '夾爪開口、軟墊壓扁量、壽司寬度變化，各含最近 5 步'). Images are added by the caller."""

    def __init__(self, env: "FragileSushiEnv", width_noise_m=1e-4, width_delay=3):
        self.env = env
        self.width = PadSensor(noise_m=width_noise_m, delay_steps=width_delay)

    def reset(self, rng):
        self.width.reset(rng)
        fp = self.env.fp
        w0 = fp.width + fp.width_err
        self.h_open = deque([self.env.gap0] * HIST, maxlen=HIST)
        self.h_pad = deque([0.0] * HIST, maxlen=HIST)
        self.h_width = deque([w0] * HIST, maxlen=HIST)
        self.width.buf = deque([w0] * (self.width.delay + 1), maxlen=self.width.delay + 1)

    def state(self, tracker: NoisyTracker, pad: PadSensor):
        """call once per control step, after tracker.update() and pad.update()"""
        e = self.env
        true_w = e.sushi_width_now() + e.fp.width_err
        # the gripper only knows its own finger position (servo reading), not how much the pads give
        self.h_open.appendleft(e.pos_to_gap(float(e.joint_state()[6])))
        self.h_pad.appendleft(pad.comp)
        self.h_width.appendleft(self.width.update(true_w))
        frag = 1000.0 * np.array([*self.h_open, *self.h_pad, *self.h_width])
        tcp = e.data.site_xpos[e.tcp].copy()
        return np.concatenate([e.joint_state(), tracker.features(tcp), frag]).astype(np.float32)


class FragileSushiEnv(SushiEnv):
    """SushiEnv with the split (compressible) sushi. Use cfg.sushi = 'shari'.

    pad: 'rigid' (group A, no pad) or 'spring' (groups B-F)."""

    def __init__(self, pad="spring", scene: SceneCfg | None = None, render=False, cameras=("front", "wrist"),
                 grip_kp=4000.0, grip_force=20.0):
        # GUESS grip_kp: a hobby position servo is much stiffer than the 400 N/m of the hard-sushi
        # scene; measure it (plan test 2 + close on a rigid 23 mm block) and put the number here.
        # GUESS grip_force: one actuator drives both fingers (the right one is mirrored), so each
        # side squeezes with at most ~grip_force / 2. 6 N (hard-sushi scene) could not even reach
        # the plan's break force of a medium sushi.
        scene = scene or SceneCfg(timestep=1 / 1200, sushi_model="split", pad=pad, grip_kp=grip_kp,
                                  grip_kv=2 * 0.8 * math.sqrt(grip_kp * 0.014), grip_force=grip_force)
        super().__init__(scene, render=render, cameras=cameras)
        m = self.model
        self.pad_kind = scene.pad
        self.g_rice_b = m.geom("rice_b").id
        self.sushi_geoms = (self.g_rice, self.g_rice_b)
        self.b_a, self.b_b = self.sushi_body, m.body("sushi_b").id
        j = m.joint("sushi_squeeze")
        self.j_sq, self.sq_qadr, self.sq_dadr = j.id, j.qposadr[0], j.dofadr[0]
        self.g_pl, self.g_pr = m.geom("pad_left").id, m.geom("pad_right").id
        self.pad_ht = scene.pad_size[2] / 2
        if self.pad_kind == "spring":
            self.j_pads = [m.joint(f"pad_{s}_slide").id for s in ("left", "right")]
            self.pad_qadr = [m.jnt_qposadr[i] for i in self.j_pads]
            self.pad_dadr = [m.jnt_dofadr[i] for i in self.j_pads]
        else:
            self.j_pads = []
        self.gap0 = self._gap_open()
        self.fp = FragileParams()

    # ------------------------------------------------------------------ geometry helpers
    def _gap_open(self):
        d = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, d)
        return self.opening(d)

    def opening(self, d=None):
        """Distance between the two gripping surfaces (pad faces), m. Includes pad compression."""
        d = d or self.data
        cl, cr = d.geom_xpos[self.g_pl], d.geom_xpos[self.g_pr]
        ax = d.geom_xmat[self.g_pl].reshape(3, 3)[:, 2]
        return abs(float(np.dot(cl - cr, ax))) - 2 * self.pad_ht

    def closing_axis(self):
        d = self.data
        a = d.geom_xpos[self.g_pl] - d.geom_xpos[self.g_pr]
        return a / (np.linalg.norm(a) + 1e-12)

    def gap_to_pos(self, gap):
        """commanded opening between the (uncompressed) pad faces, m -> gripper.pos 0..100"""
        return float(np.clip((self.gap0 - gap) / 2 / 0.025 * 100.0, 0.0, 100.0))

    def pos_to_gap(self, pos):
        return self.gap0 - 2 * 0.025 * pos / 100.0

    def sushi_center(self):
        d = self.data
        return 0.5 * (d.geom_xpos[self.g_rice] + d.geom_xpos[self.g_rice_b])

    @property
    def sushi_comp(self):
        """current compression of the sushi across its width, m (>= 0)"""
        return max(0.0, -float(self.data.qpos[self.sq_qadr]))

    def sushi_width_now(self):
        """current width of the sushi across the closing direction, m (the ball sushi overrides it)"""
        return self.fp.width + float(self.data.qpos[self.sq_qadr])

    def pad_comp(self):
        if not self.j_pads:
            return np.zeros(2)
        return np.array([self.data.qpos[a] for a in self.pad_qadr])

    def pad_forces(self):
        m, d = self.model, self.data
        f = np.zeros(2)
        c6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if (g1 in self.g_pads and g2 in self.sushi_geoms) or (g2 in self.g_pads and g1 in self.sushi_geoms):
                mujoco.mj_contactForce(m, d, i, c6)
                pad = g1 if g1 in self.g_pads else g2
                f[0 if pad == self.g_pl else 1] += abs(c6[0])
        return f

    # ------------------------------------------------------------------ api
    def reset(self, cfg: EpisodeCfg | None = None, fp: FragileParams | None = None):
        cfg = cfg or EpisodeCfg(sushi="shari", speed=0.10, start_dist=0.30)
        self.cfg = cfg
        self.fp = fp or FragileParams.sample(np.random.default_rng(cfg.seed + 11))
        fp = self.fp
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        # ---- sushi geometry / mass / stiffness for this episode
        hz = SUSHI_H / 2
        apply_sushi_params(m, fp)
        for j, da in zip(self.j_pads, getattr(self, "pad_dadr", [])):
            m.jnt_stiffness[j] = fp.k_pad
            m.dof_damping[da] = 2 * 0.7 * math.sqrt(fp.k_pad * (0.001 + m.dof_armature[da]))   # ~critical
        self.speed_scale, self.speed_jit, self.act_delay = 1.0, (0.0, 1.0, 0.0), 0
        self.img_noise = None; self.tracker_noise = None; self.dr_info = {}
        mujoco.mj_setConst(m, d)
        # ---- belt, robot, sushi on its plate (as SushiEnv.reset)
        self.s0 = -cfg.start_dist
        self._set_plates(0.0)
        d.qpos[self.arm_qadr] = self.home_q
        d.ctrl[:6] = self.home_q
        d.ctrl[6] = 0.0
        (px, py), h = self.target_plate_xy(0.0)
        yaw = h - math.pi / 2 + cfg.yaw
        zc = self.scene.track.height + 0.008 + hz + 0.001
        d.qpos[self.sushi_qadr:self.sushi_qadr + 3] = (px, py, zc)
        d.qpos[self.sushi_qadr + 3:self.sushi_qadr + 7] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        mujoco.mj_forward(m, d)
        for _ in range(int(round(0.1 / m.opt.timestep))):
            self._set_plates(d.time)
            mujoco.mj_step(m, d)
        d.time = 0.0
        self._aq = []
        # ---- episode bookkeeping
        self.t_step = 0
        self.peak_force = 0.0
        self.max_lift = 0.0
        self.force_hist = []
        self.max_comp = 0.0
        self.broken_t = None
        self.first_touch_t = self.both_touch_t = None
        self.push_ref = None
        self.push_disp = 0.0
        self.pushed_t = None
        self.contact_offset = None          # m, signed, along the closing axis, at two-finger contact
        self.contact_offset_xy = None       # m, horizontal distance at two-finger contact
        self.place_t = None
        self.release_t = None
        self.held_at_release = None
        self.crushed = False
        self.info = {}
        return self.observe(render=self.renderer is not None)

    def mark_release(self):
        """The controller calls this when it starts opening the gripper over the plate."""
        if self.release_t is None:
            self.release_t = self.data.time
            self.held_at_release = bool(self.pad_forces().min() > F_TOUCH)

    def step(self, action):
        a = np.asarray(action, np.float64).copy()
        # gripper repeatability: the real opening differs from the command by grip_bias
        a[6] = a[6] - self.fp.grip_bias / 2 / 0.025 * 100.0
        d, m = self.data, self.model
        d.ctrl[:6] = np.deg2rad(a[:6])
        d.ctrl[6] = -0.025 * np.clip(a[6], 0, 100) / 100.0
        x_break = self.fp.break_comp
        for _ in range(self.n_sub):
            self._set_plates(d.time)
            mujoco.mj_step(m, d)
            c = -d.qpos[self.sq_qadr]
            if c > self.max_comp:
                self.max_comp = c
                if c > self.fp.yield_frac * x_break:      # permanent dent
                    m.qpos_spring[self.sq_qadr] = -(c - self.fp.yield_frac * x_break)
                if self.broken_t is None and c > x_break:
                    self.broken_t = d.time
                    self.crushed = True
                    self._squash_visual()
        self.t_step += 1
        t = d.time
        f = self.pad_forces()
        fmin = float(f.min())
        self.force_hist.append(fmin)
        self.peak_force = max(self.peak_force, fmin)
        p = self.sushi_center()
        self.max_lift = max(self.max_lift, p[2] - SUSHI_H / 2 - (self.scene.track.height + 0.008))
        # ---- contact events: first touch, push before the second finger, two-finger contact
        if self.both_touch_t is None:
            plate_xy, _ = self.target_plate_xy()
            rel = p[:2] - plate_xy
            if self.first_touch_t is None and f.max() > F_TOUCH:
                self.first_touch_t, self.push_ref = t, rel.copy()
            # stop counting once the sushi is no longer on its plate (e.g. the plate wrapped around
            # at the end of the straight belt) - that is a miss, not a push
            if self.push_ref is not None and np.linalg.norm(rel) < 0.08:
                self.push_disp = max(self.push_disp, float(np.linalg.norm(rel - self.push_ref)))
                if self.pushed_t is None and self.push_disp > PUSH_LIMIT:
                    self.pushed_t = t
            if fmin > F_TOUCH:
                self.both_touch_t = t
                tcp = d.site_xpos[self.tcp]
                self.contact_offset = float(np.dot(tcp - p, self.closing_axis()))
                self.contact_offset_xy = float(np.linalg.norm(tcp[:2] - p[:2]))
        # ---- sushi arrives on the drop-off plate
        place = m.geom_pos[self.g_place]
        if self.place_t is None and np.linalg.norm(p[:2] - place[:2]) < 0.05 and p[2] - SUSHI_H / 2 < 0.008 + 0.003:
            self.place_t = t
        done = self.t_step >= self.cfg.max_steps
        return self.observe(render=self.renderer is not None), done

    def _squash_visual(self):
        for g in (self.g_rice, self.g_rice_b):
            self.model.geom_rgba[g] = (0.8, 0.55, 0.45, 1)

    def observe(self, render=True):
        obs = {
            "state": self.joint_state(),
            "grip_force": float(self.force_hist[-1]) if self.force_hist else 0.0,
            "opening": self.opening(),
            "pad_comp": float(self.pad_comp().mean()),
        }
        if render and self.renderer is not None:
            for c in self.cameras:
                self.renderer.update_scene(self.data, c)
                obs[c] = self.renderer.render().copy()
        return obs

    # ------------------------------------------------------------------ evaluation (plan section 4)
    def evaluate(self):
        fp = self.fp
        p = self.sushi_center()
        place = self.model.geom_pos[self.g_place]
        on_place = bool(np.linalg.norm(p[:2] - place[:2]) < 0.05 and p[2] < 0.04)
        lifted = self.max_lift > 0.03
        in_gripper = bool(self.pad_forces().min() > F_TOUCH and p[2] > 0.03)
        broke = self.broken_t is not None
        pushed = self.pushed_t is not None and (self.both_touch_t is None or self.pushed_t <= self.both_touch_t)
        if pushed:
            fail = "pushed"                                        # 推裂: pushed > 5 mm before both fingers
        elif broke and (self.place_t is None or self.broken_t < self.place_t):
            fail = "crushed"                                       # 夾散
        elif not lifted:
            fail = "missed"                                        # 沒夾到
        elif self.release_t is None:
            fail = "off_plate" if in_gripper else "dropped"        # never got to the release
        elif not self.held_at_release:
            fail = "dropped"                                       # 掉了: lost before the plate
        elif broke or in_gripper:
            fail = "place_bad"                                     # 放壞: broke on the plate / stuck on the pad
        elif not on_place:
            fail = "off_plate"                                     # 沒放進盤子
        else:
            fail = None
        width_now = fp.width + float(self.data.qpos[self.sq_qadr])
        mm = lambda x: None if x is None else round(1000 * x, 3)
        return dict(
            success=fail is None, fail=fail or "", fail_zh=FAIL_LABELS[fail],
            lifted=bool(lifted), placed=on_place, crushed=broke, pushed=bool(pushed),
            max_comp_mm=mm(self.max_comp), break_comp_mm=mm(fp.break_comp),
            residual_width_mm=mm(width_now), peak_force_N=round(self.peak_force, 4),
            contact_offset_mm=mm(self.contact_offset), contact_offset_xy_mm=mm(self.contact_offset_xy),
            push_mm=mm(self.push_disp),
            touch_gap_s=None if self.both_touch_t is None or self.first_touch_t is None
            else round(self.both_touch_t - self.first_touch_t, 3),
        )

    def params_row(self):
        r = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in asdict(self.fp).items()}
        r.update(speed=self.cfg.speed, yaw=round(self.cfg.yaw, 4), seed=self.cfg.seed)
        return r

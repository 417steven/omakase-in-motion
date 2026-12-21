"""Ball sushi: a rice block made of small balls held together by elastoplastic bonds.

Replaces the two-halves "split" sushi of fragile.py with something calibrated on the team's
press test (force-deformation.csv, 2026-12-07): a 51.7 x 25 x 24 mm, 17.2 g rice block pressed
from the top with a disk at ~0.8 mm/s to ~13 mm, then released.

What the data says, and how the model copies it
  * load rises faster and faster (about 0.4 N/mm at first, about 2 N/mm at 13 mm)
        -> each bond yields in compression at a force that grows with its plastic compaction
           (hardening)  fy(ep) = sy0 + sy1 * ep + sy2 * ep^2   (scaled to the bond, see below)
  * after release only about 1.3 of 13 mm comes back (the sushi stays flattened)
        -> unloading is elastic with a stiff modulus E; everything else is permanent
  * no fracture point, the block did not fall apart in the press
        -> a bond breaks only in tension, above st. The press test gives only a lower bound
           for st (the block must survive it); the value used is a GUESS on top of that bound.
  * no viscosity is visible (the force drops in the csv are the operator unloading)
        -> rate independent; bonds only carry a little damping for numerical stability.

Lattice: nx x ny x nz balls (default 6 x 3 x 3 = 54) on a box grid; every pair of balls whose
grid indices differ by at most 1 on each axis is bonded (axial, face-diagonal and body-diagonal
bonds). Balls only translate (3 slide joints each): a free-rotating sphere between two pads would
roll like a bearing. Balls do not collide with each other (they are allowed to overlap when the
block is compacted); they collide with pads, plates, the floor and the robot.

Material parameters are macroscopic (Pa), so the same values carry over to a finer lattice:
for a bond of kind w (axial 1, face diagonal w_face, body diagonal w_body) on a grid of mean
spacing s:  k = E * s * w,   force limits = sigma * s^2 * w.  A finer lattice should only need a
small re-fit, not a new search.

"Crushed" (夾散) for this model - the team has not defined it yet, so both measures are logged
every episode and the default rule can be changed afterwards without re-running:
  * permanent width loss across the sushi > crush_set (default 3 mm, 12 % of the width; it was
    2.5 mm until 2026-12-08, when the default was raised: scripts/balls_rescore.py), or
  * the block is in two or more pieces (bonds broken in tension).
Damage that happens after the sushi was lifted and is no longer held by both pads (it slipped
out and fell) counts as "dropped", not "crushed" (added 2026-12-08 after seed 50000).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import mujoco
import numpy as np

from .ball_lattice import REAL_DIMS, REAL_MASS  # noqa: E402  (press test 2026-12-07)
CRUSH_SET = 0.003                      # m, default permanent width loss that counts as crushed (GUESS)
SET_LEVELS_MM = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)   # first time each set level is passed is logged,
                                                      # so the crushed rule can be changed afterwards
PARK = (-0.30, -0.60, 0.05)            # m, where the lattice sits in the model before reset places it


from .ball_lattice import BallLattice, BallMaterial, BondModel, graded_cells  # noqa: E402,F401


# ------------------------------------------------------------------------------- MJCF
def ball_bodies_xml(parent, lat: BallLattice, sub, fmt, mass=REAL_MASS, friction=0.55, contact_timeconst=0.004,
                    park=PARK, rgba="0.97 0.97 0.93 1", root=None):
    """Add the balls under `parent` (worldbody). Body pos = park + lattice offset; the env moves
    them with their slide joints. contype 2 / conaffinity 1: balls touch everything except balls.
    lat.collide (nigiri lattice, 2026-12-09): conaffinity 3, so balls also touch balls, except the
    pairs joined by a bond (<exclude> in a <contact> section under `root`, the <mujoco> element):
    neighbours keep the bond law, and balls further apart can no longer slide into each other."""
    import os
    if os.environ.get("PRESS_CONTACT_TC"):        # contact-stiffness probe (2026-12-10); unset = unchanged
        contact_timeconst = float(os.environ["PRESS_CONTACT_TC"])
    if lat.collide and root is None:
        raise ValueError("lat.collide needs root (the <mujoco> element) for the bonded-pair excludes")
    aff = "3" if lat.collide else "1"
    if lat.collide:
        ex = sub(root, "contact")
        for a, b in lat.bonds:
            sub(ex, "exclude", body1=f"ball{a}", body2=f"ball{b}")
    for a, p in enumerate(lat.pos):
        m_ball, rad = mass * lat.mfrac[a], lat.radii[a]
        b = sub(parent, "body", name=f"ball{a}", pos=fmt(*(np.asarray(park) + p)))
        for ax, axis in zip("xyz", ("1 0 0", "0 1 0", "0 0 1")):
            sub(b, "joint", name=f"ball{a}_{ax}", type="slide", axis=axis, damping="0")
        sub(b, "geom", name=f"ballg{a}", type="sphere", size=fmt(rad), mass=f"{m_ball:.6g}",
            friction=f"{friction:g} 0.005 0.0001", condim="3", contype="2", conaffinity=aff,
            solref=f"{contact_timeconst:g} 1", solimp="0.95 0.99 0.0005", rgba=rgba)


class BallState:
    """Index arrays into an MjModel that contains ball{a} bodies (any scene)."""

    def __init__(self, m: mujoco.MjModel, lat: BallLattice):
        self.lat = lat
        self.body = np.array([m.body(f"ball{a}").id for a in range(lat.N)])
        self.qadr = np.array([[m.joint(f"ball{a}_{ax}").qposadr[0] for ax in "xyz"] for a in range(lat.N)])
        self.dadr = np.array([[m.joint(f"ball{a}_{ax}").dofadr[0] for ax in "xyz"] for a in range(lat.N)])
        self.geom = np.array([m.geom(f"ballg{a}").id for a in range(lat.N)])
        self.p0 = m.body_pos[self.body].copy()           # world position at qpos = 0
        self.geom_set = set(self.geom.tolist())

    def P(self, d):
        return self.p0 + d.qpos[self.qadr]

    def V(self, d):
        return d.qvel[self.dadr]

    def place(self, d, P):
        d.qpos[self.qadr] = np.asarray(P) - self.p0
        d.qvel[self.dadr] = 0.0

    def apply(self, d, F):
        d.qfrc_applied[self.dadr] = F

    def set_mass(self, m, total):
        m.body_mass[self.body] = total * self.lat.mfrac

    def set_friction(self, m, mu):
        m.geom_friction[self.geom, 0] = mu

    def set_rgba(self, m, rgba):
        m.geom_rgba[self.geom] = rgba


# ------------------------------------------------------------------------------- env
from .env import SushiEnv  # noqa: E402
from .fragile import FAIL_LABELS, F_TOUCH, PUSH_LIMIT, FragileParams, FragileSushiEnv  # noqa: E402
from .env import EpisodeCfg  # noqa: E402
from .scene import SceneCfg  # noqa: E402


class BallSushiEnv(FragileSushiEnv):
    """FragileSushiEnv with the ball sushi. Same controllers, sensors and episode layout; the
    sushi-specific measures (centre, yaw, compression, pad force, crushed) come from the balls.

    pad: 'rigid' (group A) or 'spring' (groups B-F)."""

    def __init__(self, pad="spring", mat: BallMaterial | None = None, n=(6, 3, 3), dims=REAL_DIMS,
                 timestep=1 / 4800, crush_set=CRUSH_SET, render=False, cameras=("front", "wrist"),
                 grip_kp=4000.0, grip_force=20.0, vary=0.10, grade=None, contact_tc=None):
        # contact_tc: solref timeconst of the ball and pad contacts (None = SceneCfg's 0.004); the
        # press-fitted materials since 2026-12-10 need the hard contact they were fitted with (0.0005)
        extra = {} if contact_tc is None else dict(contact_timeconst=float(contact_tc))
        scene = SceneCfg(timestep=timestep, sushi_model="balls", ball_n=tuple(n), ball_dims=tuple(dims), pad=pad, **extra,
                         ball_grade=None if grade is None else tuple(grade),
                         grip_kp=grip_kp, grip_kv=2 * 0.8 * math.sqrt(grip_kp * 0.014), grip_force=grip_force)
        SushiEnv.__init__(self, scene, render=render, cameras=cameras)
        m = self.model
        self.pad_kind = scene.pad
        self.lat = BallLattice(n, dims, grade)
        self.bs = BallState(m, self.lat)
        self.sushi_geoms = self.bs.geom_set
        self.g_pl, self.g_pr = m.geom("pad_left").id, m.geom("pad_right").id
        self.pad_ht = scene.pad_size[2] / 2
        if self.pad_kind == "spring":
            self.j_pads = [m.joint(f"pad_{s}_slide").id for s in ("left", "right")]
            self.pad_qadr = [m.jnt_qposadr[i] for i in self.j_pads]
            self.pad_dadr = [m.jnt_dofadr[i] for i in self.j_pads]
        else:
            self.j_pads = []
        self.gap0 = self._gap_open()
        self.mat0 = mat or BallMaterial()
        self.crush_set, self.vary = crush_set, vary
        self.H = dims[2]
        self.bonds = BondModel(self.lat, self.mat0, REAL_MASS / self.lat.N)
        self.fp = FragileParams(width=dims[1], mass=REAL_MASS, break_ratio=crush_set / dims[1])

    # ------------------------------------------------------------------ physics
    def _substep(self):
        d = self.data
        self.bs.apply(d, self.bonds.forces(self.bs.P(d), self.bs.V(d)))
        mujoco.mj_step(self.model, d)

    # ------------------------------------------------------------------ measures
    def sushi_center(self):
        return self.bs.P(self.data).mean(0)

    def sushi_yaw(self):
        P = self.bs.P(self.data)
        b = self.lat.bonds[self.lat.xbond & self.bonds.alive]
        if len(b) == 0:
            return 0.0
        v = (P[b[:, 1]] - P[b[:, 0]]).sum(0)
        return math.atan2(v[1], v[0])

    def sushi_vel(self):
        return self.bs.V(self.data).mean(0)

    def sushi_width_now(self):
        """narrowest width across the sushi (over the width rows), m. 3-D distance: until 2026-12-08 this
        used only x-y, which read a sushi lying on its side (rows vertical) as ~16 mm compressed"""
        P = self.bs.P(self.data)
        e = self.lat.row_ends
        span = np.linalg.norm(P[e[:, 1]] - P[e[:, 0]], axis=1) + self.lat.row_r
        # rest width minus the most squeezed row (rows differ at rest on the nigiri lattice; on the box
        # lattice row_rest == width0 for every row, so this is span.min() as before)
        return float(self.lat.width0 - (self.lat.row_rest - span).max())

    @property
    def sushi_comp(self):
        return max(0.0, self.lat.width0 - self.sushi_width_now())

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
        fp = fp or FragileParams.sample(np.random.default_rng(cfg.seed + 11))
        # one kind of sushi (the measured one): fixed size, +-vary on material and mass
        rng = np.random.default_rng(cfg.seed + 13)
        u = rng.uniform(1 - self.vary, 1 + self.vary, 4)
        self.mat = self.mat0.scaled(k=u[0], y=u[1], t=u[2])
        mass = REAL_MASS * (1 + (u[3] - 1) * 0.5)
        fp.width, fp.mass, fp.break_ratio = self.lat.dims[1], mass, self.crush_set / self.lat.dims[1]
        self.fp = fp
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        self.bs.set_mass(m, mass)
        self.bs.set_friction(m, fp.mu)
        self.bs.set_rgba(m, (0.97, 0.97, 0.93, 1))
        self.bonds.set_material(self.mat, mass / self.lat.N)
        self.bonds.reset()
        for j, da in zip(self.j_pads, getattr(self, "pad_dadr", [])):
            m.jnt_stiffness[j] = fp.k_pad
            m.dof_damping[da] = 2 * 0.7 * math.sqrt(fp.k_pad * (0.001 + m.dof_armature[da]))
        self.speed_scale, self.speed_jit, self.act_delay = 1.0, (0.0, 1.0, 0.0), 0
        self.img_noise = None; self.tracker_noise = None; self.dr_info = {}
        mujoco.mj_setConst(m, d)
        self.s0 = -cfg.start_dist
        self._set_plates(0.0)
        d.qpos[self.arm_qadr] = self.home_q
        d.ctrl[:6] = self.home_q
        d.ctrl[6] = 0.0
        (px, py), h = self.target_plate_xy(0.0)
        yaw = h - math.pi / 2 + cfg.yaw
        zc = self.scene.track.height + 0.008 + self.H / 2 + 0.0005
        self.bs.place(d, self.lat.world((px, py, zc), yaw))
        mujoco.mj_forward(m, d)
        for _ in range(int(round(0.1 / m.opt.timestep))):
            self._set_plates(d.time)
            self._substep()
        d.time = 0.0
        self._aq = []
        self.t_step = 0
        self.peak_force = 0.0
        self.max_lift = 0.0
        self.force_hist = []
        self.max_comp = 0.0
        self.broken_t = None
        self.crush_by = None
        self.first_touch_t = self.both_touch_t = None
        self.push_ref = None
        self.push_disp = 0.0
        self.pushed_t = None
        self.contact_offset = None
        self.contact_offset_xy = None
        self.place_t = None
        self.release_t = None
        self.held_at_release = None
        self.crushed = False
        self.n_pieces = 1
        self.t_set = {lv: None for lv in SET_LEVELS_MM}
        self.t_pieces = None
        # True when the damage happened after the sushi had been lifted and was no longer held by both
        # pads, i.e. it fell (slipped out and hit the belt / floor): that is a drop, not a crush
        self.t_set_fell = {lv: None for lv in SET_LEVELS_MM}
        self.t_pieces_fell = None
        self.broken_fell = None
        self.info = {}
        return self.observe(render=self.renderer is not None)

    def step(self, action):
        a = np.asarray(action, np.float64).copy()
        if self.act_delay > 0:            # arm lag: the command reaches the motors act_delay steps later
            if not self._aq:
                self._aq = [np.concatenate([np.rad2deg(self.home_q), [a[6]]])] * self.act_delay
            self._aq.append(a)
            a = self._aq.pop(0).copy()
        a[6] = a[6] - self.fp.grip_bias / 2 / 0.025 * 100.0
        d, m = self.data, self.model
        d.ctrl[:6] = np.deg2rad(a[:6])
        d.ctrl[6] = -0.025 * np.clip(a[6], 0, 100) / 100.0
        for _ in range(self.n_sub):
            self._set_plates(d.time)
            self._substep()
        self.t_step += 1
        t = d.time
        self.max_comp = max(self.max_comp, self.sushi_comp)
        if self.bonds.changed:
            self.n_pieces = self.bonds.pieces()
            self.bonds.changed = False
        f = self.pad_forces()
        fmin = float(f.min())
        fell = bool(self.max_lift > 0.03 and fmin <= F_TOUCH)
        wset = self.bonds.width_set()
        for lv in SET_LEVELS_MM:
            if self.t_set[lv] is None and wset > lv / 1000:
                self.t_set[lv], self.t_set_fell[lv] = t, fell
        if self.t_pieces is None and self.n_pieces >= 2:
            self.t_pieces, self.t_pieces_fell = t, fell
        if self.broken_t is None:
            by = "pieces" if self.n_pieces >= 2 else ("set" if wset > self.crush_set else None)
            if by:
                self.broken_t, self.crush_by, self.crushed, self.broken_fell = t, by, True, fell
                self._squash_visual()
        self.force_hist.append(fmin)
        self.peak_force = max(self.peak_force, fmin)
        p = self.sushi_center()
        belt_top = self.scene.track.height + 0.008
        self.max_lift = max(self.max_lift, p[2] - self.H / 2 - belt_top)
        if self.both_touch_t is None:
            plate_xy, _ = self.target_plate_xy()
            rel = p[:2] - plate_xy
            if self.first_touch_t is None and f.max() > F_TOUCH:
                self.first_touch_t, self.push_ref = t, rel.copy()
            if self.push_ref is not None and np.linalg.norm(rel) < 0.08:
                self.push_disp = max(self.push_disp, float(np.linalg.norm(rel - self.push_ref)))
                if self.pushed_t is None and self.push_disp > PUSH_LIMIT:
                    self.pushed_t = t
            if fmin > F_TOUCH:
                self.both_touch_t = t
                tcp = d.site_xpos[self.tcp]
                self.contact_offset = float(np.dot(tcp - p, self.closing_axis()))
                self.contact_offset_xy = float(np.linalg.norm(tcp[:2] - p[:2]))
        place = m.geom_pos[self.g_place]
        if self.place_t is None and np.linalg.norm(p[:2] - place[:2]) < 0.05 and p[2] - self.H / 2 < 0.008 + 0.003:
            self.place_t = t
        done = self.t_step >= self.cfg.max_steps
        return self.observe(render=self.renderer is not None), done

    def _squash_visual(self):
        self.bs.set_rgba(self.model, (0.8, 0.55, 0.45, 1))

    def evaluate(self):
        """same failure order as FragileSushiEnv.evaluate (plan section 4); 夾散 = crushed by
        permanent width loss > crush_set or by falling into pieces, before reaching the plate"""
        fp = self.fp
        p = self.sushi_center()
        place = self.model.geom_pos[self.g_place]
        on_place = bool(np.linalg.norm(p[:2] - place[:2]) < 0.05 and p[2] < 0.045)
        lifted = self.max_lift > 0.03
        in_gripper = bool(self.pad_forces().min() > F_TOUCH and p[2] > 0.03)
        broke = self.broken_t is not None
        crushed_by_grip = broke and not self.broken_fell      # a sushi that fell and burst is "dropped"
        pushed = self.pushed_t is not None and (self.both_touch_t is None or self.pushed_t <= self.both_touch_t)
        if pushed:
            fail = "pushed"
        elif crushed_by_grip and (self.place_t is None or self.broken_t < self.place_t):
            fail = "crushed"
        elif not lifted:
            fail = "missed"
        elif self.release_t is None:
            fail = "off_plate" if in_gripper else "dropped"
        elif not self.held_at_release:
            fail = "dropped"
        elif broke or in_gripper:
            fail = "place_bad"
        elif not on_place:
            fail = "off_plate"
        else:
            fail = None
        mm = lambda x: None if x is None else round(1000 * x, 3)
        return dict(
            success=fail is None, fail=fail or "", fail_zh=FAIL_LABELS[fail],
            lifted=bool(lifted), placed=on_place, crushed=broke, pushed=bool(pushed),
            max_comp_mm=mm(self.max_comp), break_comp_mm=mm(fp.break_comp),
            residual_width_mm=mm(self.sushi_width_now()), peak_force_N=round(self.peak_force, 4),
            contact_offset_mm=mm(self.contact_offset), contact_offset_xy_mm=mm(self.contact_offset_xy),
            push_mm=mm(self.push_disp),
            touch_gap_s=None if self.both_touch_t is None or self.first_touch_t is None
            else round(self.both_touch_t - self.first_touch_t, 3),
            perm_set_mm=mm(self.bonds.width_set()), pieces=int(self.bonds.pieces()),
            bonds_broken=int(self.bonds.n_broken), crush_by=self.crush_by or "",
            # for re-scoring with another crushed rule (see scripts/eval_balls.py reclassify)
            place_t=self.place_t, release_t=self.release_t, held_at_release=self.held_at_release,
            in_gripper_end=in_gripper, t_pieces=self.t_pieces, broken_fell=self.broken_fell,
            t_pieces_fell=self.t_pieces_fell,
            **{f"t_set_{lv:g}mm": self.t_set[lv] for lv in SET_LEVELS_MM},
            **{f"t_set_fell_{lv:g}mm": self.t_set_fell[lv] for lv in SET_LEVELS_MM},
        )

    def params_row(self):
        r = super().params_row()
        r.update({f"mat_{k}": round(v, 3) for k, v in asdict(self.mat).items()})
        return r


__all__ = ["BallMaterial", "BallLattice", "BondModel", "BallState", "BallSushiEnv", "ball_bodies_xml",
           "REAL_DIMS", "REAL_MASS", "CRUSH_SET", "FAIL_LABELS"]

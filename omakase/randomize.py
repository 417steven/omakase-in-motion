"""Domain randomization (Tobin et al. 2017) for the sushi scene.

Re-sampled at every env.reset() from the episode seed, so an episode is reproducible:
same EpisodeCfg -> same lights / colours / camera offsets / physics.

  env = SushiEnv(); env.dr = DomainRandomizer()          # default ranges
  env = SushiEnv(); env.dr = DomainRandomizer(level=0)   # nominal scene (= no DR)

Ranges are moderate on purpose: big enough that the policy cannot rely on exact colours or
exact camera pose, small enough that a 100-200 demo dataset still covers it.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class DRCfg:
    # lighting
    light_scale: tuple = (0.5, 1.5)        # multiplies each light's diffuse
    light_tint: float = 0.12               # per-channel colour tint of each light
    light_pos: float = 0.30                # m, jitter of light positions
    light_dir: float = 0.30                # jitter of light direction vectors (then renormalised)
    ambient: tuple = (0.10, 0.40)          # headlight ambient
    # colours: hue/brightness jitter around the nominal colour
    color_jitter: float = 0.15             # per-channel additive on table/belt/plate/arm/floor/place
    color_swap_p: float = 0.25             # chance a background material gets a completely random colour
    sushi_jitter: float = 0.06             # small: neta colour is what tells nigiri from tamago
    # cameras (the real mounts will not be exactly where the sim puts them)
    front_pos: float = 0.02                # m
    front_rot_deg: float = 3.0
    wrist_pos: float = 0.005
    wrist_rot_deg: float = 2.0
    fovy_deg: float = 3.0
    # physics
    friction_scale: tuple = (0.7, 1.3)     # sushi + pads
    mass_scale: tuple = (0.8, 1.25)        # sushi
    kp_scale: tuple = (0.85, 1.15)         # arm + gripper position servos
    # ---- v2 only (all off in v1) -----------------------------------------------------------
    v2: bool = False
    kp_log: tuple = (0.5, 2.0)             # arm servo gain, log-uniform (Cello gains are guesses)
    grip_kp_log: tuple = (0.75, 1.33)      # gripper servo gain, log-uniform (narrower: crush force)
    latency_steps: int = 4                 # control latency 0..4 steps (0..133 ms)
    speed_scale: tuple = (0.7, 1.3)        # belt speed x
    speed_wobble: float = 0.15             # belt speed +-15 % slow wobble
    texture_p: float = 0.7                 # chance a table / belt / floor material gets a random texture
    extra_light_p: float = 0.5
    shadow_flip_p: float = 0.3
    distractors: int = 5                   # up to N random objects around the workspace
    img_gain: tuple = (0.6, 1.4)           # exposure
    img_gamma: tuple = (0.7, 1.4)
    img_sigma: float = 8.0                 # pixel noise (0..255 scale)
    img_blur_p: float = 0.3
    # tracker / detector failure modes (the sim mask is perfect, a real detector is not)
    det_depth_noise: float = 0.003
    det_dropout: float = 0.3
    det_miss_p: float = 0.1                # whole frame without detection
    det_bias_px: float = 3.0               # mask shifted by a few pixels
    det_calib: float = 0.004               # camera extrinsic error (m)
    det_fp_p: float = 0.05                 # spurious blob

    @staticmethod
    def make_v2(**kw) -> "DRCfg":
        """Wider ranges + things v1 did not randomize at all."""
        base = dict(light_scale=(0.3, 1.8), light_tint=0.25, light_pos=0.5, light_dir=0.5, ambient=(0.05, 0.5),
                    color_jitter=0.25, color_swap_p=0.5, sushi_jitter=0.10,
                    front_pos=0.03, front_rot_deg=5.0, wrist_pos=0.008, wrist_rot_deg=3.0, fovy_deg=5.0,
                    friction_scale=(0.5, 1.5), mass_scale=(0.7, 1.4), v2=True)
        base.update(kw)
        return DRCfg(**base)


class ImageNoise:
    """Per-episode camera model: exposure, gamma, blur and sensor noise."""

    def __init__(self, rng, c: "DRCfg", L: float):
        self.rng = rng
        self.p = {}
        for cam in ("front", "wrist"):
            g = 1 + (rng.uniform(*c.img_gain) - 1) * L
            gm = 1 + (rng.uniform(*c.img_gamma) - 1) * L
            self.p[cam] = dict(gain=max(g, 0.2), gamma=max(gm, 0.3), sigma=rng.uniform(0, c.img_sigma * L),
                               blur=rng.random() < min(c.img_blur_p * L, 0.8))

    def apply(self, img, cam):
        p = self.p.get(cam)
        if p is None:
            return img
        x = img.astype(np.float32) / 255.0
        x = np.clip(x * p["gain"], 0, 1) ** p["gamma"]
        if p["blur"]:
            x = (x + np.roll(x, 1, 0) + np.roll(x, -1, 0) + np.roll(x, 1, 1) + np.roll(x, -1, 1)) / 5
        if p["sigma"] > 0:
            x = x + self.rng.normal(0, p["sigma"] / 255.0, x.shape).astype(np.float32)
        return (np.clip(x, 0, 1) * 255).astype(np.uint8)


BG_MATERIALS = ("table", "belt", "plate", "arm", "arm_dark")
BG_GEOMS = ("floor", "place_plate")


class DomainRandomizer:
    def __init__(self, cfg: DRCfg | None = None, level: float = 1.0, physics: bool = True,
                 phys_cap: float | None = None):
        self.cfg = cfg or DRCfg()
        self.level = level          # 0 = off, 1 = default ranges, 2 = twice as wide
        # physics ranges stop growing at phys_cap (beyond ~1.25 even the scripted expert fails a lot:
        # 3x servo gain + 200 ms latency is not a robot anyone would deploy)
        self.phys_cap = phys_cap
        self.physics = physics
        self._nominal = None

    # ------------------------------------------------------------------ helpers
    def _save(self, env):
        m = env.model
        cams = {c: m.camera(c).id for c in ("front", "wrist")}
        self._nominal = dict(
            light_diffuse=m.light_diffuse.copy(), light_pos=m.light_pos.copy(), light_dir=m.light_dir.copy(),
            ambient=m.vis.headlight.ambient.copy(), mat_rgba=m.mat_rgba.copy(), geom_rgba=m.geom_rgba.copy(),
            cam_pos=m.cam_pos.copy(), cam_quat=m.cam_quat.copy(), cam_fovy=m.cam_fovy.copy(),
            geom_friction=m.geom_friction.copy(), body_mass=m.body_mass.copy(),
            gainprm=m.actuator_gainprm.copy(), biasprm=m.actuator_biasprm.copy(), cams=cams,
            mat_texid=m.mat_texid.copy(), mat_texrepeat=m.mat_texrepeat.copy(),
            light_active=m.light_active.copy(), light_castshadow=m.light_castshadow.copy())

    def restore(self, env):
        m, n = env.model, self._nominal
        m.light_diffuse[:] = n["light_diffuse"]; m.light_pos[:] = n["light_pos"]; m.light_dir[:] = n["light_dir"]
        m.vis.headlight.ambient[:] = n["ambient"]
        m.mat_rgba[:] = n["mat_rgba"]
        m.cam_pos[:] = n["cam_pos"]; m.cam_quat[:] = n["cam_quat"]; m.cam_fovy[:] = n["cam_fovy"]
        m.geom_friction[:] = n["geom_friction"]
        m.actuator_gainprm[:] = n["gainprm"]; m.actuator_biasprm[:] = n["biasprm"]
        m.mat_texid[:] = n["mat_texid"]; m.mat_texrepeat[:] = n["mat_texrepeat"]
        m.light_active[:] = n["light_active"]; m.light_castshadow[:] = n["light_castshadow"]
        for g in BG_GEOMS:
            gid = m.geom(g).id
            m.geom_rgba[gid] = n["geom_rgba"][gid]

    @staticmethod
    def _small_rot(rng, deg):
        axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, axis, np.deg2rad(rng.uniform(-deg, deg)))
        return q

    def _scale(self, rng, lo_hi):
        lo, hi = lo_hi
        return 1 + (rng.uniform(lo, hi) - 1) * self.level

    # ------------------------------------------------------------------ main
    def apply(self, env, rng: np.random.Generator):
        """Called by env.reset() after the sushi geometry/colour/mass are set, before mj_setConst."""
        if self._nominal is None:
            self._save(env)
        self.restore(env)
        if self.level <= 0:
            return {}
        c, L, m = self.cfg, self.level, env.model
        info = {}

        # lights
        for i in range(m.nlight):
            s = self._scale(rng, c.light_scale)
            tint = 1 + rng.uniform(-c.light_tint, c.light_tint, 3) * L
            m.light_diffuse[i] = np.clip(self._nominal["light_diffuse"][i] * s * tint, 0, 1)
            m.light_pos[i] += rng.uniform(-c.light_pos, c.light_pos, 3) * L
            d = self._nominal["light_dir"][i] + rng.uniform(-c.light_dir, c.light_dir, 3) * L
            m.light_dir[i] = d / np.linalg.norm(d)
        lo, hi = c.ambient
        mid = (lo + hi) / 2
        m.vis.headlight.ambient[:] = np.clip(mid + (rng.uniform(lo, hi) - mid) * L, 0, 1)

        # background colours
        for name in BG_MATERIALS:
            mid_ = m.material(name).id
            rgb = self._nominal["mat_rgba"][mid_, :3]
            if rng.random() < c.color_swap_p * min(L, 1):
                rgb = rng.uniform(0.1, 0.95, 3)
            else:
                rgb = rgb + rng.uniform(-c.color_jitter, c.color_jitter, 3) * L
            m.mat_rgba[mid_, :3] = np.clip(rgb, 0.02, 1)
        for name in BG_GEOMS:
            gid = m.geom(name).id
            rgb = self._nominal["geom_rgba"][gid, :3] + rng.uniform(-c.color_jitter, c.color_jitter, 3) * L
            m.geom_rgba[gid, :3] = np.clip(rgb, 0.02, 1)
        # sushi: small jitter on top of the per-type colour env.reset() just set
        for gid in (env.g_rice, env.g_neta):
            m.geom_rgba[gid, :3] = np.clip(m.geom_rgba[gid, :3] + rng.uniform(-c.sushi_jitter, c.sushi_jitter, 3) * L, 0, 1)

        # cameras
        for cam, dp, dr in (("front", c.front_pos, c.front_rot_deg), ("wrist", c.wrist_pos, c.wrist_rot_deg)):
            cid = self._nominal["cams"][cam]
            m.cam_pos[cid] = self._nominal["cam_pos"][cid] + rng.uniform(-dp, dp, 3) * L
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, self._nominal["cam_quat"][cid], self._small_rot(rng, dr * L))
            m.cam_quat[cid] = q
            m.cam_fovy[cid] = self._nominal["cam_fovy"][cid] + rng.uniform(-c.fovy_deg, c.fovy_deg) * L

        # physics
        Lp = L if self.phys_cap is None else min(L, self.phys_cap)
        if self.physics:
            fs = 1 + (rng.uniform(*c.friction_scale) - 1) * Lp
            for gid in (env.g_rice, env.g_neta, *env.g_pads):
                m.geom_friction[gid, 0] = self._nominal["geom_friction"][gid, 0] * fs
            ms = 1 + (rng.uniform(*c.mass_scale) - 1) * Lp
            m.body_mass[env.sushi_body] *= ms            # env.reset() already set the per-type mass
            ks = 1 + (rng.uniform(*c.kp_scale) - 1) * Lp
            for a in range(m.nu):                        # position servo: gain kp, bias -kp*q
                m.actuator_gainprm[a, 0] = self._nominal["gainprm"][a, 0] * ks
                m.actuator_biasprm[a, 1] = self._nominal["biasprm"][a, 1] * ks
            info.update(friction=fs, mass=ms, kp=ks)
        if c.v2:
            info.update(self._apply_v2(env, rng))
        return info

    # ------------------------------------------------------------------ v2 extras
    def _apply_v2(self, env, rng):
        c, L, m, d = self.cfg, self.level, env.model, env.data
        Lp = L if self.phys_cap is None else min(L, self.phys_cap)
        info = {}
        # servo gains: log-uniform, much wider than v1 (overrides the v1 kp scaling)
        if self.physics:
            for a in range(m.nu):
                lo, hi = c.grip_kp_log if a == m.nu - 1 else c.kp_log
                ks = float(np.exp(rng.uniform(np.log(lo), np.log(hi)) * Lp))
                m.actuator_gainprm[a, 0] = self._nominal["gainprm"][a, 0] * ks
                m.actuator_biasprm[a, 1] = self._nominal["biasprm"][a, 1] * ks
            info["kp_arm"] = float(m.actuator_gainprm[0, 0] / self._nominal["gainprm"][0, 0])
            env.act_delay = int(rng.integers(0, int(round(c.latency_steps * Lp)) + 1))
            env.speed_scale = max(0.3, 1 + (rng.uniform(*c.speed_scale) - 1) * Lp)
            env.speed_jit = (rng.uniform(0, c.speed_wobble * Lp), 2 * np.pi / rng.uniform(1.0, 4.0),
                             rng.uniform(0, 2 * np.pi))
            info.update(latency=env.act_delay, speed_scale=env.speed_scale)
        # textures on table / belt / floor-coloured table
        rgb_role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
        tex_ids = [m.texture(n).id for n in ("grid", "dr_noise", "dr_check", "dr_grad")]
        for name in ("table", "belt"):
            mid_ = m.material(name).id
            if rng.random() < min(c.texture_p * L, 1.0):
                m.mat_texid[mid_, rgb_role] = int(rng.choice(tex_ids))
                r = float(rng.uniform(1, 12))
                m.mat_texrepeat[mid_] = (r, r * rng.uniform(0.5, 2))
        # lights
        dl = m.light("dr_light").id
        m.light_active[dl] = rng.random() < min(c.extra_light_p * L, 1.0)
        for i in range(m.nlight):
            if rng.random() < c.shadow_flip_p * min(L, 1):
                m.light_castshadow[i] = not m.light_castshadow[i]
        # distractors around (not on) the workspace
        nd = int(rng.integers(0, min(int(round(c.distractors * L)), 6) + 1))
        mat = m.material("distractor").id
        m.mat_rgba[mat, :3] = rng.uniform(0.05, 0.95, 3)
        for i in range(6):
            bid = m.body(f"distractor{i}").mocapid[0]
            if i < nd:
                if rng.random() < 0.6:     # behind the belt
                    x, y = rng.uniform(0.40, 0.62), rng.uniform(-0.40, 0.40)
                else:                      # left of the arm, away from the drop-off plate
                    x, y = rng.uniform(-0.15, 0.18), rng.uniform(-0.45, -0.18)
                d.mocap_pos[bid] = (x, y, 0.03)
                q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.array([0, 0, 1.0]), rng.uniform(0, 2 * np.pi))
                d.mocap_quat[bid] = q
            else:
                d.mocap_pos[bid] = (0, 0, -1 - i * 0.1)
        info["distractors"] = nd
        # camera model + detector failure modes
        env.img_noise = ImageNoise(np.random.default_rng(rng.integers(1 << 31)), c, L)
        env.tracker_noise = dict(depth_noise_m=c.det_depth_noise * L, dropout=min(c.det_dropout * L, 0.6),
                                 miss_p=min(c.det_miss_p * L, 0.4), bias_px=c.det_bias_px * L,
                                 calib_err_m=c.det_calib * L, fp_p=min(c.det_fp_p * L, 0.3))
        return info

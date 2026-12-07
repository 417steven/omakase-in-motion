"""GEM-style decomposition (arXiv 2508.14042): a non-learned tracker follows the moving sushi,
the learned policy only outputs the *interaction* relative to it.

Tracker  : front RGB-D camera -> sushi pixel mask -> 3D points -> top-surface centroid,
           long-axis yaw (PCA) and belt velocity (least squares over the last 0.33 s).
           In sim the mask comes from MuJoCo's segmentation render (stand-in for a real
           detector such as SAM2 / colour thresholding); depth noise, pixel dropout and a
           small camera-calibration error are added so it is not perfect.
Action   : 9-dim  [dx dy dz | x y z | yaw | grip | flag]
           flag < 0.5 : TCP target = tracked sushi (+ v * TAU) + (dx, dy, dz)   ("tracking mode")
           flag >= 0.5: TCP target = (x, y, z) in the world                      ("free mode")
           yaw = gripper closing direction (rad, world), grip = 0..100 as before.
Controller turns the TCP target into joint commands with the same IK the expert uses.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .env import FPS

TAU = 0.12          # s, how far ahead the tracking base is predicted (feed-forward)
TRACK_FEATS = ["sushi_rel_x", "sushi_rel_y", "sushi_rel_z", "sushi_vx", "sushi_vy",
               "sushi_cos2yaw", "sushi_sin2yaw", "sushi_seen"]
ACTION_NAMES = ["rel_x", "rel_y", "rel_z", "abs_x", "abs_y", "abs_z", "yaw", "gripper", "free_flag"]


class SushiTracker:
    def __init__(self, env, depth_noise_m=0.0015, dropout=0.15, calib_err_m=0.002, window=30, min_px=15,
                 rng=None):
        self.env = env
        m = env.model
        self.h, self.w = env.scene.img_h, env.scene.img_w
        self.r_depth = mujoco.Renderer(m, self.h, self.w); self.r_depth.enable_depth_rendering()
        self.r_seg = mujoco.Renderer(m, self.h, self.w); self.r_seg.enable_segmentation_rendering()
        self.cam = m.camera("front").id
        self.geoms = np.array([env.g_rice, env.g_neta])
        self.depth_noise, self.dropout, self.calib_err = depth_noise_m, dropout, calib_err_m
        self._base = (depth_noise_m, dropout, calib_err_m)
        self.miss_p = self.fp_p = 0.0; self.bias = (0, 0)
        self.window, self.min_px = window, min_px
        self.rng = rng or np.random.default_rng(0)
        vv, uu = np.mgrid[0:self.h, 0:self.w]
        self.uu, self.vv = uu.astype(np.float64), vv.astype(np.float64)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        # detector failure modes for this episode: defaults, or what DR v2 put on env.tracker_noise
        n = dict(depth_noise_m=self._base[0], dropout=self._base[1], calib_err_m=self._base[2],
                 miss_p=0.0, bias_px=0.0, fp_p=0.0)
        n.update(getattr(self.env, "tracker_noise", None) or {})
        self.depth_noise, self.dropout, self.calib_err = n["depth_noise_m"], n["dropout"], n["calib_err_m"]
        self.miss_p, self.fp_p = n["miss_p"], n["fp_p"]
        self.bias = np.round(self.rng.normal(0, n["bias_px"], 2)).astype(int) if n["bias_px"] > 0 else (0, 0)
        self.hist = []                 # (t, xyz)
        self.p = None; self.v = np.zeros(2); self.yaw = 0.0; self.seen = False
        # per-episode extrinsic calibration error (a real camera is never perfectly calibrated)
        self.calib = self.rng.normal(0, self.calib_err, 3)
        self.max_px = 0

    def _points(self):
        e = self.env
        self.r_seg.update_scene(e.data, "front"); seg = self.r_seg.render()
        mask = np.isin(seg[..., 0], self.geoms) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        if self.miss_p > 0 and self.rng.random() < self.miss_p:       # detector missed this frame
            return None
        if self.bias[0] or self.bias[1]:                               # mask slightly off the object
            mask = np.roll(mask, (int(self.bias[0]), int(self.bias[1])), (0, 1))
        if self.fp_p > 0 and self.rng.random() < self.fp_p:            # spurious blob somewhere else
            r, cc = self.rng.integers(0, self.h - 8), self.rng.integers(0, self.w - 8)
            mask = mask.copy(); mask[r:r + 8, cc:cc + 8] = True
        if self.dropout > 0:
            mask &= self.rng.random(mask.shape) > self.dropout
        if mask.sum() < self.min_px:
            return None
        self.r_depth.update_scene(e.data, "front"); depth = self.r_depth.render()
        d = depth[mask] + self.rng.normal(0, self.depth_noise, mask.sum())
        fovy = math.radians(e.model.cam_fovy[self.cam])
        f = 0.5 * self.h / math.tan(fovy / 2)
        cx, cy = (self.w - 1) / 2, (self.h - 1) / 2
        xc = (self.uu[mask] - cx) / f * d
        yc = -(self.vv[mask] - cy) / f * d
        zc = -d
        R = e.data.cam_xmat[self.cam].reshape(3, 3)
        pts = (R @ np.stack([xc, yc, zc])).T + e.data.cam_xpos[self.cam] + self.calib
        return pts

    def update(self):
        """Call once per control step (after env.reset / env.step).

        Constant-velocity model (the belt moves steadily): least-squares line through the last
        ~1 s of accepted measurements; occluded / partial views are rejected and the line is
        extrapolated through them."""
        t = self.env.data.time
        pts = self._points()
        if pts is not None and self.hist:
            ref = max(h[2] for h in self.hist)
            if len(pts) < 0.6 * ref:          # gripper is hiding part of the sushi
                pts = None
        if pts is not None:
            # a sloppy mask bleeds onto the gripper above the sushi: nothing on a plate is taller
            # than ~3.5 cm, so drop points above that (belt height is known scene geometry)
            ztop = self.env.scene.track.height + 0.008 + 0.035
            pts = pts[pts[:, 2] < ztop]
            if len(pts) < self.min_px:
                pts = None
        if pts is not None:
            # robust to spurious blobs: keep the points around the median (largest cluster)
            med = np.median(pts[:, :2], 0)
            pts = pts[np.linalg.norm(pts[:, :2] - med, axis=1) < 0.035]
            if len(pts) < self.min_px:
                pts = None
        if pts is not None:
            top = pts[pts[:, 2] > np.percentile(pts[:, 2], 95) - 0.004]
            c = top.mean(0)
            xy = top[:, :2] - top[:, :2].mean(0)
            if len(xy) >= 5:
                w, V = np.linalg.eigh(xy.T @ xy)
                ax = V[:, -1]
                self.yaw = math.atan2(ax[1], ax[0])      # long axis, defined modulo pi
            self.hist.append((t, c, len(pts)))
            self.hist = self.hist[-self.window:]
            self.seen = True
        if not self.hist:
            return self.p
        ts = np.array([h[0] for h in self.hist]); ps = np.array([h[1] for h in self.hist])
        if len(ts) >= 5:
            A = np.stack([ts - ts[-1], np.ones_like(ts)], 1)
            coef = np.linalg.lstsq(A, ps[:, :2], rcond=None)[0]
            v, xy_last = coef[0], coef[1]
            n = np.linalg.norm(v)
            self.v = v if n < 0.15 else v / n * 0.15
        else:
            xy_last = ps[-1, :2]
            self.v = np.zeros(2)
        p = np.array([*(xy_last + self.v * (t - ts[-1])), np.median(ps[:, 2])])
        self.p = p
        return self.p

    def base(self):
        """Tracking-mode origin: predicted sushi top TAU seconds ahead."""
        if self.p is None:
            return None
        b = self.p.copy(); b[:2] += self.v * TAU
        return b

    def features(self, tcp):
        if self.p is None:
            return np.zeros(len(TRACK_FEATS), np.float32)
        rel = self.p - tcp
        return np.array([*rel, *self.v, math.cos(2 * self.yaw), math.sin(2 * self.yaw), float(self.seen)],
                        np.float32)


def encode_action(tracker, cmd_pos, yaw, grip, free):
    """Expert command -> 9-dim decomposed action label."""
    b = tracker.base()
    if b is None or free:
        rel = np.zeros(3)
    else:
        rel = cmd_pos - b
    return np.array([*rel, *cmd_pos, yaw, grip, 1.0 if free else 0.0], np.float32)


class DecomposedController:
    """9-dim policy action -> 7-dim joint command (deg + gripper) via IK."""

    def __init__(self, env, tracker, ik):
        self.env, self.tracker, self.ik = env, tracker, ik
        self.q_cmd = None

    def reset(self):
        self.q_cmd = self.env.data.qpos[self.env.arm_qadr].copy()

    def __call__(self, a):
        from .expert import grasp_R
        a = np.asarray(a, np.float64)
        b = self.tracker.base()
        if a[8] < 0.5 and b is not None:
            target = b + a[0:3]
        else:
            target = a[3:6]
        self.q_cmd, _ = self.ik.solve(self.q_cmd, target, grasp_R(a[6]), iters=15)
        return np.concatenate([np.rad2deg(self.q_cmd), [a[7]]]).astype(np.float32)

"""Sushi tracker on the fixed front camera, same outputs as the sim trackers
(omakase.tracker.SushiTracker / omakase.fragile.NoisyTracker): p = sushi centre (world, m),
v = belt-plane velocity (m/s), yaw = long axis (rad, modulo pi), seen.

Detection: yellow HSV mask inside the image region of the belt (the wooden table is yellowish
too), largest blob. No depth: every blob pixel is cast as a ray onto the horizontal plane at
the sushi's mid height (belt top + H/2). The top face lands slightly beyond the true footprint
and the near side faces slightly short of it, so the mid plane keeps the centroid nearly
unbiased; --bias-mm can remove what is left (measured with a sushi at a known spot).
Velocity: least-squares line through the last `window` accepted centres, as in the sim.

    ..\\.venv-starai\\Scripts\\python.exe front_tracker.py                 # live view
    ..\\.venv-starai\\Scripts\\python.exe front_tracker.py --record run1   # also save frames + CSV
    ..\\.venv-starai\\Scripts\\python.exe front_tracker.py --replay run1   # rerun on saved frames
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
W, H = 640, 480
SUSHI_LWH_M = (0.0517, 0.025, 0.024)     # yellow mock-up, sim nominal size
# the mock-up is a pale yellow: H 29-38, S 50-115; the wooden table is H 15-22, S 35-65
HSV_LO, HSV_HI = (25, 35, 110), (45, 255, 255)
TRACK_Y_MAX_M = 0.25   # picks happen near y = 0: ignore the far end of the belt (cables, plugs)
MERGE_PX = 45                                       # yellow pieces split by the black bands
# measured 2026-12-19: sushi at (302.0, 58.8) mm by ruler, raw estimate (307.7, 64.6): the
# 8 mm error lay along the camera's viewing direction (perpendicular part -1.5 mm)
VIEW_BIAS_M = 0.008
GATE_M = 0.06          # while tracking, ignore yellow blobs farther than this from the prediction
LOST_S = 1.0           # forget the sushi after this long without a measurement
SMEAR_GAIN = 1.0       # scale of the side-face smear removed before the yaw fit (1 = geometric)
YAW_METHOD = "moments" # "box": fit the projected 3D box to the silhouette (tested: not better); "moments"
TRACK_FEATS = ["sushi_rel_x", "sushi_rel_y", "sushi_rel_z", "sushi_vx", "sushi_vy",
               "sushi_cos2yaw", "sushi_sin2yaw", "sushi_seen"]


def polygon_cov(p):
    """area and covariance of a filled polygon (vertices in order)"""
    x, y = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    a = cr.sum() / 2
    if abs(a) < 1e-12:
        return 0.0, np.zeros((2, 2))
    cx = ((x + x1) * cr).sum() / (6 * a)
    cy = ((y + y1) * cr).sum() / (6 * a)
    ixx = ((x * x + x * x1 + x1 * x1) * cr).sum() / 12
    iyy = ((y * y + y * y1 + y1 * y1) * cr).sum() / 12
    ixy = ((x * y1 + 2 * x * y + 2 * x1 * y1 + x1 * y) * cr).sum() / 24
    cov = np.array([[ixx / a - cx * cx, ixy / a - cx * cy], [ixy / a - cx * cy, iyy / a - cy * cy]])
    return abs(a), cov


def load_camera(intr_name="camera_front_intrinsics.json", extr_name="camera_front_extrinsics.json"):
    intr = json.loads((HERE / intr_name).read_text())
    extr = json.loads((HERE / extr_name).read_text())
    T = np.array(extr["T_world_cam"], np.float64)
    T[:3, 3] /= 1000.0                                   # mm -> m
    return np.array(intr["K"]), np.array(intr["dist"]), T


class FrontTracker:
    def __init__(self, K, dist, T_world_cam, scene: dict, window=30, min_px=40,
                 hsv_lo=HSV_LO, hsv_hi=HSV_HI, sushi_lwh=SUSHI_LWH_M, bias_m=(0.0, 0.0), vmax=0.15,
                 view_bias_m=VIEW_BIAS_M):
        self.view_bias = view_bias_m
        self.K, self.dist, self.T = K, dist, T_world_cam
        self.belt_z = scene["belt_height_m"]
        self.z_mid = self.belt_z + sushi_lwh[2] / 2
        self.lwh = sushi_lwh
        self.window, self.min_px, self.vmax = window, min_px, vmax
        self.hsv_lo, self.hsv_hi = np.array(hsv_lo), np.array(hsv_hi)
        self.bias = np.array(bias_m, np.float64)
        bx, bw = scene["belt_centerline_x_m"], scene["belt_width_m"]
        y0 = scene.get("belt_upstream_end_y_m", -0.35)
        y1 = min(scene.get("belt_downstream_end_y_m", 0.35), TRACK_Y_MAX_M)
        self.belt_xy = (bx - bw / 2, bx + bw / 2, y0, y1)
        # image region where a sushi on the belt can appear: belt outline at z = belt and at the
        # sushi top, a little wider than the belt
        m = 0.01
        pts = []
        for z in (self.belt_z, self.belt_z + sushi_lwh[2] + 0.01):
            for x in (bx - bw / 2 - m, bx + bw / 2 + m):
                for y in (y0, y1):
                    pts.append((x, y, z))
        pix = self.project(np.array(pts))
        self.roi = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(self.roi, cv2.convexHull(np.round(pix).astype(np.int32)), 255)
        self.reset()

    # ---- geometry ------------------------------------------------------------------------
    def project(self, pts_w):
        T_cw = np.linalg.inv(self.T)
        rvec, _ = cv2.Rodrigues(T_cw[:3, :3])
        p, _ = cv2.projectPoints(np.asarray(pts_w, np.float64), rvec, T_cw[:3, 3], self.K, self.dist)
        return p.reshape(-1, 2)

    def rays_to_plane(self, pix, z):
        """undistorted pixel rays intersected with the world plane at height z -> (N, 3)"""
        n = cv2.undistortPoints(np.asarray(pix, np.float64).reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)
        d_cam = np.column_stack([n, np.ones(len(n))])
        d = d_cam @ self.T[:3, :3].T
        o = self.T[:3, 3]
        s = (z - o[2]) / d[:, 2]
        return o + d * s[:, None]

    # ---- detection -----------------------------------------------------------------------
    def detect(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lo, self.hsv_hi) & self.roi
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
        # the black bands split the mock-up into pieces: group pieces whose centres are within
        # MERGE_PX (single-link), each group's filled convex hull is one candidate
        idx = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 6]
        group = {i: i for i in idx}

        def root(i):
            while group[i] != i:
                i = group[i]
            return i
        for a in idx:
            for b in idx:
                if a < b and np.linalg.norm(cent[a] - cent[b]) < MERGE_PX:
                    group[root(b)] = root(a)
        cands = []
        for g in {root(i) for i in idx}:
            members = [i for i in idx if root(i) == g]
            if sum(stats[i, cv2.CC_STAT_AREA] for i in members) < self.min_px / 2:
                continue
            pts = np.column_stack(np.nonzero(np.isin(lab, members)))[:, ::-1].astype(np.int32)
            hull = cv2.convexHull(pts)
            blob = np.zeros_like(mask)
            cv2.fillConvexPoly(blob, hull, 255)
            cands.append((blob, hull))
        return cands, mask

    def measure(self, blob, hull):
        """blob mask -> (centre xyz, yaw, footprint area m^2) on the mid-height plane"""
        vv, uu = np.nonzero(blob)
        step = max(1, len(uu) // 1500)
        pts = self.rays_to_plane(np.column_stack([uu[::step], vv[::step]]), self.z_mid)
        c = pts.mean(0)
        # the top face dominates the blob and lands beyond the true centre, along the camera's
        # horizontal viewing direction: pull the centre back toward the camera by view_bias
        u = c[:2] - self.T[:2, 3]
        c[:2] -= self.view_bias * u / np.linalg.norm(u)
        c[:2] += self.bias
        # shape of the hull on the plane (uniform in world area, not in pixels)
        hp = self.rays_to_plane(hull.reshape(-1, 2), self.z_mid)[:, :2]
        area, cov = polygon_cov(hp)
        # the visible side faces smear the footprint along the horizontal viewing direction u
        # by s = H / tan(depression); a uniform smear adds s^2/12 * u u^T to the covariance
        d = hp.mean(0) - self.T[:2, 3]
        dist = np.linalg.norm(d)
        u = d / dist
        s = self.lwh[2] * dist / (self.T[2, 3] - self.z_mid)
        cov = cov - SMEAR_GAIN * s * s / 12.0 * np.outer(u, u)
        w, V = np.linalg.eigh(cov)
        ax = V[:, -1]
        yaw = math.atan2(ax[1], ax[0])
        if YAW_METHOD == "box":
            yaw = self.fit_box_yaw(hull.reshape(-1, 2), c[:2], yaw)
        return c, yaw, area

    def box_outline(self, cxy, yaw):
        """image outline (convex hull) of the sushi box standing on the belt at cxy with this yaw"""
        L, W, H = self.lwh
        ca, sa = math.cos(yaw), math.sin(yaw)
        pts = []
        for z in (self.belt_z, self.belt_z + H):
            for a, b in ((L, W), (L, -W), (-L, -W), (-L, W)):
                pts.append([cxy[0] + ca * a / 2 - sa * b / 2, cxy[1] + sa * a / 2 + ca * b / 2, z])
        return cv2.convexHull(self.project(pts).astype(np.float32)).reshape(-1, 2)

    def fit_box_yaw(self, hull_px, cxy, yaw0):
        """yaw (and a small centre shift) maximising the overlap of the projected box with the hull"""
        x0, y0 = np.floor(hull_px.min(0)).astype(int) - 25
        w, h = (np.ceil(hull_px.max(0)).astype(int) + 25) - (x0, y0)
        if w <= 0 or h <= 0 or w * h > 400 * 400:
            return yaw0
        ref = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(ref, np.round(hull_px - (x0, y0)).astype(np.int32), 1)
        n_ref = int(ref.sum())
        if n_ref == 0:
            return yaw0
        buf = np.zeros_like(ref)

        def iou(c, a):
            buf[:] = 0
            cv2.fillConvexPoly(buf, np.round(self.box_outline(c, a) - (x0, y0)).astype(np.int32), 1)
            inter = int(np.count_nonzero(buf & ref))
            return inter / (n_ref + int(buf.sum()) - inter)

        c = np.asarray(cxy, float)
        best_a = max(np.radians(np.arange(0, 180, 4)), key=lambda a: iou(c, a))
        for _ in range(2):                                  # centre, then yaw, refined locally
            shifts = [np.array([dx, dy]) for dx in (-0.004, 0, 0.004) for dy in (-0.004, 0, 0.004)]
            c = c + max(shifts, key=lambda d: iou(c + d, best_a))
            best_a = max(best_a + np.radians(np.arange(-4, 4.5, 1)), key=lambda a: iou(c, a))
        return math.remainder(best_a, math.pi)

    # ---- tracking (same model as the sim trackers) ----------------------------------------
    def reset(self):
        self.hist = []
        self.yaws = []
        self.p, self.v, self.yaw, self.seen = None, np.zeros(2), 0.0, False
        self.last_blob = None
        self.last_meas = None
        self.area_ref = 0.0
        self.t_seen = None

    def predicted(self, t):
        if self.p is None or self.t_seen is None:
            return None
        return self.p[:2] + self.v * (t - self.t_last)

    def update(self, frame, t):
        cands, mask = self.detect(frame)
        self.last_mask, self.last_blob = mask, None
        meas = None
        x0, x1, y0, y1 = self.belt_xy
        full = self.lwh[0] * self.lwh[1]                    # top-face area, m^2
        pred = self.predicted(t)
        best = None
        for blob, hull in cands:
            c, yaw, area = self.measure(blob, hull)
            on_belt = x0 - 0.015 < c[0] < x1 + 0.015 and y0 - 0.01 < c[1] < y1 + 0.01
            sized = 0.4 * full < area < 4.0 * full           # top face plus visible sides
            if not (on_belt and sized):
                continue
            # tracking: the candidate nearest the prediction; otherwise the biggest one
            score = np.linalg.norm(c[:2] - pred) if pred is not None else -area
            if pred is not None and score > GATE_M:
                continue
            if best is None or score < best[0]:
                best = (score, blob, c, yaw, area)
        if best is not None:
            _, blob, c, yaw, area = best
            self.last_blob = blob
            hidden = self.area_ref > 0 and area < 0.6 * self.area_ref   # gripper covering part of it
            if not hidden:
                meas = c
                self.area_ref = max(self.area_ref * 0.98, area)
                self.hist = (self.hist + [(t, c)])[-self.window:]
                self.yaws = (self.yaws + [(math.cos(2 * yaw), math.sin(2 * yaw))])[-self.window:]
                cs = np.mean(self.yaws, 0)
                self.yaw = 0.5 * math.atan2(cs[1], cs[0])
                self.seen = True
                self.t_seen = t
        self.last_meas = meas
        # lost: nothing for LOST_S, or the prediction has left the belt -> forget it
        if self.t_seen is not None and (t - self.t_seen > LOST_S or
                                        (self.p is not None and self.p[1] > y1 + 0.03)):
            self.reset()
            self.last_mask = mask
            return None
        if not self.hist:
            return None
        ts = np.array([h[0] for h in self.hist])
        ps = np.array([h[1] for h in self.hist])
        if len(ts) >= 5:
            A = np.stack([ts - ts[-1], np.ones_like(ts)], 1)
            coef = np.linalg.lstsq(A, ps[:, :2], rcond=None)[0]
            v, xy_last = coef[0], coef[1]
            n = np.linalg.norm(v)
            self.v = v if n < self.vmax else v / n * self.vmax
        else:
            xy_last, self.v = ps[-1, :2], np.zeros(2)
        self.p = np.array([*(xy_last + self.v * (t - ts[-1])), np.median(ps[:, 2])])
        self.t_last = t
        return self.p

    def features(self, tcp):
        if self.p is None:
            return np.zeros(len(TRACK_FEATS), np.float32)
        rel = self.p - np.asarray(tcp)
        return np.array([*rel, *self.v, math.cos(2 * self.yaw), math.sin(2 * self.yaw), float(self.seen)],
                        np.float32)

    # ---- drawing -------------------------------------------------------------------------
    def draw(self, frame):
        out = frame.copy()
        x0, x1, y0, y1 = self.belt_xy
        z = self.belt_z
        belt = self.project([(x0, y0, z), (x0, y1, z), (x1, y1, z), (x1, y0, z)])
        cv2.polylines(out, [np.round(belt).astype(np.int32)], True, (0, 255, 255), 1)
        if self.last_blob is not None:
            cnts, _ = cv2.findContours(self.last_blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, (255, 0, 255), 1)
        if self.p is not None:
            L, Wd, Hh = self.lwh
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            corners = []
            for zz in (self.belt_z, self.belt_z + Hh):
                for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
                    dx, dy = a * L / 2, b * Wd / 2
                    corners.append((self.p[0] + c * dx - s * dy, self.p[1] + s * dx + c * dy, zz))
            q = np.round(self.project(corners)).astype(np.int32)
            for i in range(4):
                cv2.line(out, tuple(q[i]), tuple(q[(i + 1) % 4]), (0, 0, 255), 1)
                cv2.line(out, tuple(q[4 + i]), tuple(q[4 + (i + 1) % 4]), (0, 0, 255), 2)
                cv2.line(out, tuple(q[i]), tuple(q[4 + i]), (0, 0, 255), 1)
            tip = self.project([self.p, (*(self.p[:2] + self.v * 0.5), self.p[2])])
            cv2.arrowedLine(out, tuple(np.round(tip[0]).astype(int)), tuple(np.round(tip[1]).astype(int)),
                            (255, 255, 0), 2, tipLength=0.3)
        return out


def make_tracker(**kw):
    K, dist, T = load_camera()
    scene = json.loads((HERE / "real_scene.json").read_text())
    return FrontTracker(K, dist, T, scene, **kw)


def status_text(trk):
    if trk.p is None:
        return "no sushi"
    p = 1000 * trk.p
    return (f"p = ({p[0]:6.1f}, {p[1]:7.1f}, {p[2]:5.1f}) mm   v = ({1000 * trk.v[0]:5.1f}, {1000 * trk.v[1]:6.1f}) mm/s"
            f"   yaw {math.degrees(trk.yaw):6.1f} deg   {'seen' if trk.last_meas is not None else 'predicted'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=2)
    ap.add_argument("--record", help="save frames and estimates to logs/front_<name>/")
    ap.add_argument("--replay", help="run on logs/front_<name>/ frames instead of the camera")
    ap.add_argument("--image", help="run once on a single image and save the overlay")
    ap.add_argument("--bias-mm", type=float, nargs=2, default=(0.0, 0.0))
    args = ap.parse_args()
    trk = make_tracker(bias_m=(args.bias_mm[0] / 1000, args.bias_mm[1] / 1000))

    if args.image:
        frame = cv2.imread(args.image)
        trk.update(frame, 0.0)
        out = trk.draw(frame)
        p = HERE / "renders" / ("tracker_" + Path(args.image).stem + ".png")
        cv2.imwrite(str(p), out)
        cv2.imwrite(str(p.with_name(p.stem + "_mask.png")), trk.last_mask)
        print(status_text(trk))
        print("overlay:", p)
        return

    if args.replay:
        d = HERE / "logs" / f"front_{args.replay}"
        rows = list(csv.DictReader(open(d / "frames.csv")))
        out_rows = []
        for r in rows:
            frame = cv2.imread(str(d / r["file"]))
            trk.update(frame, float(r["t"]))
            out_rows.append(row_of(trk, float(r["t"])))
        write_csv(d / "replay.csv", out_rows)
        print(f"{len(rows)} frames; last: {status_text(trk)}; wrote {d / 'replay.csv'}")
        return

    import tkinter as tk
    from PIL import Image, ImageTk
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    if not cap.isOpened():
        raise SystemExit(f"camera {args.camera} not available")
    rec_dir = None
    if args.record:
        rec_dir = HERE / "logs" / f"front_{args.record}"
        rec_dir.mkdir(parents=True, exist_ok=True)
    frames_csv, est_rows = [], []
    root = tk.Tk()
    root.title("front tracker  (r = reset, q = quit)")
    label = tk.Label(root)
    label.pack()
    status = tk.Label(root, anchor="w", font=("Consolas", 11))
    status.pack(fill="x")
    t0 = time.perf_counter()

    def key(ev):
        k = ev.keysym.lower()
        if k == "r":
            trk.reset()
        elif k in ("q", "escape"):
            root.destroy()

    def tick():
        ok, frame = cap.read()
        if ok:
            t = time.perf_counter() - t0
            trk.update(frame, t)
            if rec_dir is not None:
                name = f"f{len(frames_csv):05d}.jpg"
                cv2.imwrite(str(rec_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                frames_csv.append({"file": name, "t": f"{t:.4f}"})
                est_rows.append(row_of(trk, t))
            img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(trk.draw(frame), cv2.COLOR_BGR2RGB)))
            label.configure(image=img)
            label.image = img
            status.config(text=status_text(trk) + (f"   rec {len(frames_csv)}" if rec_dir else ""))
        root.after(1, tick)

    root.bind("<Key>", key)
    tick()
    root.mainloop()
    cap.release()
    if rec_dir is not None:
        write_csv(rec_dir / "frames.csv", frames_csv)
        write_csv(rec_dir / "live.csv", est_rows)
        print(f"saved {len(frames_csv)} frames to {rec_dir}")


def row_of(trk, t):
    p = trk.p if trk.p is not None else [np.nan] * 3
    m = trk.last_meas if getattr(trk, "last_meas", None) is not None else [np.nan] * 3
    return {"t": f"{t:.4f}", "px": p[0], "py": p[1], "pz": p[2], "vx": trk.v[0], "vy": trk.v[1],
            "yaw_deg": math.degrees(trk.yaw), "mx": m[0], "my": m[1], "seen": int(trk.seen)}


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

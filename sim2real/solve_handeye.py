"""Solve the wrist camera pose on link6 (and the marker pose on the belt) from hand-eye captures.

Unknowns: X = T_link6_cam, Y = T_world_marker (12 parameters). Each capture gives the
four marker corners in the image and the Cello angles -> FK via the omakase sim model.
Minimises corner reprojection error (pixels) with a robust loss.

    ..\\cello-sushi-sim\\.venv\\Scripts\\python.exe solve_handeye.py
    ..\\cello-sushi-sim\\.venv\\Scripts\\python.exe solve_handeye.py --synthetic   # self-test
Camera frames follow OpenCV (x right, y down, z forward).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str((HERE.parent if (HERE.parent / "omakase").is_dir() else HERE.parent / "omakase-in-motion")))
sys.path.insert(0, str(HERE))
from omakase.scene import SceneCfg, build_xml  # noqa: E402
import mapping  # noqa: E402

MJ2CV = np.diag([1.0, -1.0, -1.0])  # MuJoCo camera (y up, looks -z) -> OpenCV camera


def T(R, t):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


def inv(M):
    return T(M[:3, :3].T, -M[:3, :3].T @ M[:3, 3])


def pack(M):
    return np.r_[Rot.from_matrix(M[:3, :3]).as_rotvec(), M[:3, 3]]


def unpack(p):
    return T(Rot.from_rotvec(p[:3]).as_matrix(), p[3:6])


def project(P_cam, K, dist):
    x, y = P_cam[:, 0] / P_cam[:, 2], P_cam[:, 1] / P_cam[:, 2]
    k1, k2, p1, p2, k3 = dist[:5]
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.c_[K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]]


class Arm:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_string(build_xml(SceneCfg()))
        self.d = mujoco.MjData(self.m)
        self.qadr = [self.m.joint(f"joint{i}").qposadr[0] for i in range(1, 7)]
        self.l6 = self.m.body("link6").id
        cam = self.m.camera("wrist").id
        R_mj = np.zeros(9)
        mujoco.mju_quat2Mat(R_mj, self.m.cam_quat[cam])
        self.X_design = T(R_mj.reshape(3, 3) @ MJ2CV, self.m.cam_pos[cam].copy())

    def link6(self, real_deg, mp):
        sim = mapping.real_to_sim(real_deg, mp)
        self.d.qpos[self.qadr] = np.deg2rad(sim[:6])
        mujoco.mj_kinematics(self.m, self.d)
        return T(self.d.xmat[self.l6].reshape(3, 3).copy(), self.d.xpos[self.l6].copy())


def residuals(p, Ts, obs, P_marker, K, dist):
    X, Y = unpack(p[:6]), unpack(p[6:])
    out = []
    for Tw6, uv in zip(Ts, obs):
        Tcm = inv(X) @ inv(Tw6) @ Y
        P = (Tcm[:3, :3] @ P_marker.T).T + Tcm[:3, 3]
        out.append((project(P, K, dist) - uv).ravel())
    return np.concatenate(out)


def solve(Ts, obs, P_marker, K, dist, X0, pnp0):
    Y0 = Ts[0] @ X0 @ pnp0
    p0 = np.r_[pack(X0), pack(Y0)]
    r = least_squares(residuals, p0, args=(Ts, obs, P_marker, K, dist), loss="soft_l1", f_scale=2.0)
    return unpack(r.x[:6]), unpack(r.x[6:]), r


def report(X, Y, r, Ts, obs, P_marker, K, dist, X_design, names):
    res = r.fun.reshape(len(obs), 4, 2)
    per = np.sqrt((res ** 2).sum(-1).mean(-1))
    dpos = (X[:3, 3] - X_design[:3, 3]) * 1000
    drot = np.degrees(Rot.from_matrix(X_design[:3, :3].T @ X[:3, :3]).magnitude())
    look = X[:3, :3] @ [0, 0, 1]
    normal = Y[:3, :3] @ [0, 0, 1]
    tilt = np.degrees(np.arccos(abs(normal[2])))
    lines = [f"captures: {len(obs)}, reprojection RMS {np.sqrt((res ** 2).sum(-1).mean()):.2f} px",
             "per capture px: " + ", ".join(f"{n}:{e:.1f}" for n, e in zip(names, per)),
             f"camera in link6 (mm): {np.round(X[:3, 3] * 1000, 1)}  design {np.round(X_design[:3, 3] * 1000, 1)}"
             f"  -> moved {np.linalg.norm(dpos):.1f} mm, rotated {drot:.1f} deg vs sim design",
             f"camera look direction in link6: {np.round(look, 3)}",
             f"marker in world (mm): {np.round(Y[:3, 3] * 1000, 1)}  (expect x~300, z~42 if on the belt)",
             f"marker tilt from horizontal: {tilt:.1f} deg (expect ~0)"]
    return lines, per


def synthetic(arm, K, dist, P_marker, n=15, seed=0):
    rng = np.random.default_rng(seed)
    X_true = arm.X_design @ T(Rot.from_euler("xyz", rng.normal(0, 3, 3), degrees=True).as_matrix(),
                              rng.normal(0, 0.008, 3))
    Y_true = T(Rot.from_euler("z", 20, degrees=True).as_matrix(), [0.30, 0.01, 0.042])
    mp = mapping.load()
    Ts, obs, pnps = [], [], []
    while len(obs) < n:
        deg = [rng.uniform(-25, 25), rng.uniform(-20, 20), rng.uniform(0, 40), rng.uniform(-40, 40),
               rng.uniform(30, 90), rng.uniform(-60, 60), 0]
        Tw6 = arm.link6(deg, mp)
        Tcm = inv(X_true) @ inv(Tw6) @ Y_true
        P = (Tcm[:3, :3] @ P_marker.T).T + Tcm[:3, 3]
        if (P[:, 2] < 0.05).any():
            continue
        uv = project(P, K, dist)
        if not ((uv > 5) & (uv < [635, 475])).all():
            continue
        Ts.append(Tw6)
        obs.append(uv + rng.normal(0, 0.5, uv.shape))
        pnps.append(Tcm)
    X, Y, r = solve(Ts, obs, P_marker, K, dist, arm.X_design, pnps[0])
    ex = np.linalg.norm(X[:3, 3] - X_true[:3, 3]) * 1000
    er = np.degrees(Rot.from_matrix(X_true[:3, :3].T @ X[:3, :3]).magnitude())
    ey = np.linalg.norm(Y[:3, 3] - Y_true[:3, 3]) * 1000
    print(f"synthetic: camera error {ex:.2f} mm / {er:.2f} deg, marker error {ey:.2f} mm, "
          f"rms {np.sqrt(np.mean(r.fun ** 2) * 2):.2f} px")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--captures", default=str(HERE / "handeye_captures.json"))
    ap.add_argument("--intrinsics", default=str(HERE / "camera_wrist_intrinsics.json"))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--drop-px", type=float, default=5.0, help="drop captures above this error and re-solve")
    ap.add_argument("--exclude", default="", help="comma-separated capture numbers to leave out, e.g. 01,02,12")
    args = ap.parse_args()

    intr = json.loads(Path(args.intrinsics).read_text(encoding="utf-8"))
    K, dist = np.array(intr["K"]), np.array(intr["dist"])
    arm = Arm()
    if args.synthetic:
        s = 0.04 / 2
        synthetic(arm, K, dist, np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]]))
        return

    data = json.loads(Path(args.captures).read_text(encoding="utf-8"))
    s = data["marker_mm"] / 1000 / 2
    P_marker = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])
    mp = mapping.load()
    caps = data["captures"]
    skip = {x.strip().zfill(2) for x in args.exclude.split(",") if x.strip()}
    caps = [c for c in caps if c["image"].removesuffix(".png").removeprefix("capture_") not in skip]
    if len(caps) < 6:
        raise SystemExit(f"only {len(caps)} captures; need at least 6 (12-20 recommended)")
    Ts = [arm.link6(c["cello_deg"], mp) for c in caps]
    obs = [np.array(c["corners_px"]) for c in caps]
    names = [c["image"].removesuffix(".png").removeprefix("capture_") for c in caps]
    pnp0 = T(Rot.from_rotvec(caps[0]["pnp_rvec"]).as_matrix(), caps[0]["pnp_tvec"])
    X, Y, r = solve(Ts, obs, P_marker, K, dist, arm.X_design, pnp0)
    lines, per = report(X, Y, r, Ts, obs, P_marker, K, dist, arm.X_design, names)
    keep = per <= args.drop_px
    if not keep.all() and keep.sum() >= 6:
        lines.append(f"dropped captures {[n for n, k in zip(names, keep) if not k]} (> {args.drop_px} px); re-solved")
        Ts = [t for t, k in zip(Ts, keep) if k]
        obs = [o for o, k in zip(obs, keep) if k]
        names = [n for n, k in zip(names, keep) if k]
        X, Y, r = solve(Ts, obs, P_marker, K, dist, X, inv(X) @ inv(Ts[0]) @ Y)
        lines += report(X, Y, r, Ts, obs, P_marker, K, dist, arm.X_design, names)[0]
    print("\n".join(lines))

    R_mj = X[:3, :3] @ MJ2CV
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R_mj.ravel())
    out = {"T_link6_cam_opencv": X.tolist(), "T_world_marker": Y.tolist(),
           "mujoco_camera_in_link6": {"pos": X[:3, 3].tolist(), "quat_wxyz": q.tolist(),
                                      "fovy_deg": intr["vfov_deg"]},
           "captures_used": names, "captures_excluded": sorted(skip), "rms_px": float(np.sqrt((r.fun.reshape(-1, 2) ** 2).sum(-1).mean())),
           "report": lines}
    (HERE / "camera_wrist_extrinsics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved camera_wrist_extrinsics.json")


if __name__ == "__main__":
    main()

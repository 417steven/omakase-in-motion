"""Absolute TCP accuracy check: send the gripper to known points over the belt, measure by ruler.

For each target point the arm moves there (gripper pointing down, fingers nearly closed, closing
axis along the belt), takes a front-camera image, then asks for three ruler readings of the point
midway between the two fingertips:
  edge  = distance from the NEAR long belt edge (arm side) towards the far edge, mm
  end   = distance from the UPSTREAM black frame end of the belt, mm
  h     = height of the fingertips above the green belt surface, mm
Press Enter alone to skip a point. Results go to logs/tcp_check_<stamp>.json; fit_joint_offsets()
in this file turns them into joint zero corrections.

  $py tcp_check.py                 # real arm, default 5 points
  $py tcp_check.py --backend dry   # plan only
  $py tcp_check.py --fit logs/tcp_check_XXXX.json
  $py tcp_check.py --points 300 0 --yaws -90 0 -45 --gaps 12 35     # gripper offset check
  $py tcp_check.py --fit-gripper logs/tcp_check_A.json logs/tcp_check_B.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str((HERE.parent if (HERE.parent / "omakase").is_dir() else HERE.parent / "omakase-in-motion")))
import mapping  # noqa: E402

PAD_BELOW_TCP_M = 0.010          # fingertips reach this far below the TCP (pad centre)
DEFAULT_POINTS_MM = [(300, 0), (300, -120), (300, 120), (265, 0), (335, 0)]


def scene():
    return json.loads((HERE / "real_scene.json").read_text())


def world_from_ruler(edge_mm, end_mm, h_mm, sc):
    near_edge_x = sc["belt_centerline_x_m"] - sc["belt_width_m"] / 2
    return np.array([near_edge_x + edge_mm / 1000,
                     sc["belt_upstream_end_y_m"] + end_mm / 1000,
                     sc["belt_height_m"] + h_mm / 1000 + PAD_BELOW_TCP_M])


def snap_front(path, tcp_w):
    """one front-camera frame with the FK TCP drawn on it (magenta)"""
    import cv2
    from front_tracker import load_camera
    K, dist, T = load_camera()
    cap = cv2.VideoCapture(2, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    img = None
    for _ in range(15):
        ok, f = cap.read()
        img = f if ok else img
    cap.release()
    if img is None:
        return
    Tcw = np.linalg.inv(T)
    for p, col in ((tcp_w, (255, 0, 255)), ((tcp_w[0], tcp_w[1], scene()["belt_height_m"]), (255, 255, 255))):
        pc = Tcw[:3, :3] @ np.asarray(p) + Tcw[:3, 3]
        uv = cv2.projectPoints(pc.reshape(1, 3), np.zeros(3), np.zeros(3), K, dist)[0].ravel()
        cv2.circle(img, (int(uv[0]), int(uv[1])), 5, col, -1)
    cv2.imwrite(str(path), img)


def fit_joint_offsets(path, joints=(0, 1, 2, 4)):
    """least-squares sim-joint offsets (deg) so that FK(q_meas + d) matches the ruler points"""
    from omakase.env import SushiEnv
    from omakase.expert import IK
    ik = IK(SushiEnv(render=False, cameras=()))
    data = json.loads(Path(path).read_text())
    rows = [r for r in data["points"] if r.get("measured_m") is not None]
    if len(rows) < 2:
        raise SystemExit("need at least 2 measured points")
    Q = np.deg2rad([r["q_meas_sim_deg"][:6] for r in rows])
    P = np.array([r["measured_m"] for r in rows])

    def resid(d):
        out = []
        for q, p in zip(Q, P):
            qq = q.copy()
            qq[list(joints)] += d
            out.append(ik.fk(qq)[0] - p)
        return np.concatenate(out)

    d = np.zeros(len(joints))
    for _ in range(20):                       # Gauss-Newton with numeric Jacobian
        r0 = resid(d)
        J = np.stack([(resid(d + e) - r0) / 1e-5 for e in np.eye(len(d)) * 1e-5], 1)
        step = np.linalg.lstsq(J, -r0, rcond=None)[0]
        d += step
        if np.abs(step).max() < 1e-7:
            break
    before = resid(np.zeros(len(joints))).reshape(-1, 3) * 1000
    after = resid(d).reshape(-1, 3) * 1000
    print("error before (FK - ruler, mm):")
    for r, e in zip(rows, before):
        print(f"  target {np.round(np.array(r['target_m']) * 1000)}  {np.round(e, 1)}  |{np.linalg.norm(e):.1f}|")
    print("offsets (sim deg):", {f"Motor_{j}": round(math.degrees(x), 2) for j, x in zip(joints, d)})
    print("error after fit (mm):")
    for e in after:
        print(f"  {np.round(e, 1)}  |{np.linalg.norm(e):.1f}|")
    return dict(zip(joints, np.rad2deg(d)))


def fit_gripper(paths):
    """belt -> arm (rotation, shift) plus the real finger-centre offset from the model TCP,
    expressed along the closing axis (a, grows with the gap by k) and across it (b):
        R(rot) (ruler + shift) = FK_tcp + R(yaw) [a0 + k (gap - 12), b0]
    points without yaw/gap (first check) were taken at yaw -90 and a 12.4 mm gap"""
    rows = []
    for pth in paths:
        for r in json.loads(Path(pth).read_text())["points"]:
            if r.get("measured_m") is not None:
                rows.append((np.array(r["measured_m"][:2]), np.array(r["tcp_fk_m"][:2]),
                             math.radians(r.get("yaw_deg", -90.0)), r.get("gap_mm", 12.4) / 1000))
    if len(rows) < 4:
        raise SystemExit("need at least 4 measured points")

    def rot(a):
        return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])

    def resid(x):
        th, sx, sy, a0, b0, k = x
        out = []
        for m, f, yaw, gap in rows:
            out.append(rot(th) @ (m + [sx, sy]) - f - rot(yaw) @ [a0 + k * (gap - 0.012), b0])
        return np.concatenate(out)

    def solve(free):
        x = np.array([math.radians(2.39), -0.0008, -0.0249, 0.0, 0.0, 0.0])
        for _ in range(30):
            r0 = resid(x)
            J = np.stack([(resid(x + e) - r0) / 1e-6 for e in np.eye(6) * 1e-6], 1)[:, free]
            step = np.linalg.lstsq(J, -r0, rcond=None)[0]
            x[free] += step
            if np.abs(step).max() < 1e-9:
                break
        return x

    for name, free in (("frame only", [0, 1, 2]), ("frame + offset", [0, 1, 2, 3, 4]),
                       ("frame + offset + gap", [0, 1, 2, 3, 4, 5])):
        n_yaw = len({round(r[2], 2) for r in rows})
        n_gap = len({round(r[3] * 1000) for r in rows})
        if len(rows) * 2 <= len(free) or (3 in free and n_yaw < 2) or (5 in free and n_gap < 2):
            continue
        x = solve(free)
        e = resid(x).reshape(-1, 2) * 1000
        print(f"{name:22s} rot {math.degrees(x[0]):5.2f} deg  shift ({1000 * x[1]:6.1f}, {1000 * x[2]:6.1f}) mm  "
              f"a0 {1000 * x[3]:5.1f}  b0 {1000 * x[4]:5.1f} mm  k {x[5]:5.2f}   "
              f"rms {math.sqrt((e ** 2).sum(1).mean()):.1f} mm  max {np.linalg.norm(e, axis=1).max():.1f}")
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("dry", "real"), default="real")
    ap.add_argument("--port")
    ap.add_argument("--h-mm", type=float, default=20.0, help="target fingertip height above the belt")
    ap.add_argument("--points", type=float, nargs="+", help="x y pairs in world mm")
    ap.add_argument("--grip", type=float, default=80.0, help="sim gripper 0..100 (80 = ~12 mm gap)")
    ap.add_argument("--speed", type=float, default=15.0, help="deg/s")
    ap.add_argument("--yaws", type=float, nargs="+", default=[-90.0], help="hand yaws (closing axis, deg)")
    ap.add_argument("--gaps", type=float, nargs="+", help="finger gaps in mm (instead of --grip)")
    ap.add_argument("--fit", help="only fit joint offsets from a saved result file")
    ap.add_argument("--fit-gripper", nargs="+", help="fit belt-to-arm + finger-centre offset from result files")
    args = ap.parse_args()
    if args.fit:
        fit_joint_offsets(args.fit)
        return
    if args.fit_gripper:
        fit_gripper(args.fit_gripper)
        return

    from cello_io import Monitor, RealCello
    from command_layer import CommandLayer, Limits, WorkspaceGuard
    from runner import LOG_DIR, Runner, Stop
    from omakase.env import SushiEnv
    from omakase.expert import IK, grasp_R

    sc = scene()
    pts = DEFAULT_POINTS_MM if not args.points else list(zip(args.points[::2], args.points[1::2]))
    m = mapping.load()
    ik = IK(SushiEnv(render=False, cameras=()))
    z_tcp = sc["belt_height_m"] + args.h_mm / 1000 + PAD_BELOW_TCP_M
    backend = RealCello(args.port, dry_run=args.backend == "dry")
    guard = WorkspaceGuard()
    limits = Limits.build(backend.calibration, m).including(backend.start_pose)
    run = Runner(backend, CommandLayer(m, limits, guard),
                 Monitor(limits.bounds, track_limit_deg=1e9 if args.backend == "dry" else 20.0),
                 realtime=True, log_name=f"tcp_check_{args.backend}")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = {"h_mm": args.h_mm, "points": []}
    seeds = [np.deg2rad([0, 7, 23, 0, 60, 40])]

    def solve(pos, R, grip):
        best = min((ik.solve(s, pos, R, iters=400) for s in seeds), key=lambda r: r[1])
        if best[1] > 1e-3:
            raise RuntimeError(f"IK failed for {np.round(pos * 1000)} mm (err {best[1] * 1000:.1f} mm)")
        seeds.insert(0, best[0])
        return list(np.rad2deg(best[0])) + [grip]

    grips = [args.grip] if not args.gaps else [float(np.clip((52.3 - g) / 2 / 25.0 * 100.0, 0, 100)) for g in args.gaps]
    combos = [(x, y, yaw, g) for (x, y) in pts for yaw in args.yaws for g in grips]

    try:
        run.start()
        for i, (x, y, yaw, grip) in enumerate(combos):
            R = grasp_R(math.radians(yaw))
            target = np.array([x / 1000, y / 1000, z_tcp])
            above = solve(target + [0, 0, 0.05], R, grip)
            touch = solve(target, R, grip)
            print(f"\npoint {i + 1}/{len(combos)}: TCP target {np.round(target * 1000, 1)} mm "
                  f"(fingertips {args.h_mm:.0f} mm above the belt), hand yaw {yaw:.0f} deg, sim gripper {grip:.0f}")
            print("  expected ruler readings: edge "
                  f"{x - 1000 * (sc['belt_centerline_x_m'] - sc['belt_width_m'] / 2):.0f} mm, "
                  f"end {y - 1000 * sc['belt_upstream_end_y_m']:.0f} mm, h {args.h_mm:.0f} mm")
            if args.backend == "real":
                input("  Enter to move (Ctrl+C aborts) ")
            run.move_to(above, speed_deg_s=args.speed)
            run.move_to(touch, speed_deg_s=args.speed * 0.6)
            for _ in range(20):
                run.step(touch, "settle")
            real = backend.read()[0]
            q_meas = mapping.real_to_sim(real, m)
            tcp = guard.fk(q_meas[:6])
            print(f"  TCP from measured joints: {np.round(tcp * 1000, 1)} mm")
            img = LOG_DIR / f"tcp_check_{stamp}_p{i + 1}.jpg"
            try:
                snap_front(img, tcp)
            except Exception as e:                      # camera is optional
                print("  front image skipped:", e)
            rec = {"target_m": target.tolist(), "yaw_deg": yaw, "gap_mm": max(0.0, (real[6] - 1.4) * 0.641),
                   "q_cmd_sim_deg": touch, "q_meas_sim_deg": list(q_meas),
                   "real_deg": list(real), "tcp_fk_m": list(map(float, tcp)), "measured_m": None}
            if args.backend == "real":
                s = input("  centre between the two fingertips: 'edge end h' in mm (Enter = skip): ").strip()
                if s:
                    e, n, h = (float(v) for v in s.replace(",", " ").split())
                    p = world_from_ruler(e, n, h, sc)
                    rec["ruler_mm"] = [e, n, h]
                    rec["measured_m"] = p.tolist()
                    print(f"  measured TCP {np.round(p * 1000, 1)} mm, FK minus measured "
                          f"{np.round((np.array(tcp) - p) * 1000, 1)} mm")
            out["points"].append(rec)
            run.move_to(above, speed_deg_s=args.speed)
            run.layer.reset(run.layer.last)
    except Stop as e:
        print("STOPPED:", e)
    except KeyboardInterrupt:
        print("aborted by user; the servos hold the last target")
    finally:
        path = LOG_DIR / f"tcp_check_{stamp}.json"
        path.write_text(json.dumps(out, indent=1))
        print("results:", path)
        print("log:", run.save())
        backend.close()
    n = sum(r["measured_m"] is not None for r in out["points"])
    if n >= 2 and len(args.yaws) == 1 and not args.gaps:
        fit_joint_offsets(path)


if __name__ == "__main__":
    main()

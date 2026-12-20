"""First real grasp: a still sushi on the stopped belt, found with the wrist camera.

  1. move to the view pose (hand-eye capture 08 by default), find the yellow sushi
  2. sushi centre = camera ray through the blob centre intersected with the plane z = belt + 18 mm,
     plus a fixed correction (--dx-mm / --dy-mm, measured with the marker at this view pose);
     the long axis from the blob's min-area rectangle -> fingers close across the width
  3. open, move above, descend so the pad centre is --grasp-z-mm above the belt
  4. close at --close-mm-s; stop when the measured gripper lags the target by --block-deg
     (fingers blocked by the sushi), then hold a small squeeze
  5. lift --lift-mm, hold, put it back, open, go up
Every motion waits for Enter first.

  $py grasp_static.py
  $py grasp_static.py --backend dry          # detect + plan only, nothing moves
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str((HERE.parent if (HERE.parent / "omakase").is_dir() else HERE.parent / "omakase-in-motion")))
import mapping  # noqa: E402
from cello_io import Monitor, RealCello  # noqa: E402
from command_layer import CommandLayer, Limits, WorkspaceGuard  # noqa: E402
from runner import FPS, Runner, Stop  # noqa: E402
from solve_handeye import Arm  # noqa: E402

GAP0_MM = 52.3                       # sim finger gap at gripper 0
FINGER_MASK = (160, 480, 170)        # image region (x0, x1, y0..bottom) covered by the fingers


def gap_to_sim(gap_mm):
    return float(np.clip((GAP0_MM - gap_mm) / 2 / 25.0 * 100.0, 0.0, 100.0))


def grab(cam_index, n=8):
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"camera {cam_index} not available")
    try:
        for _ in range(10):
            cap.read()
        frames = [cap.read()[1] for _ in range(n)]
    finally:
        cap.release()
    frames = [f for f in frames if f is not None]
    if not frames:
        raise RuntimeError("camera returned no frames")
    return np.median(np.stack(frames), 0).astype(np.uint8)


def find_yellow(img, hsv_lo, hsv_hi, min_area=300):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(hsv_lo), np.array(hsv_hi))
    x0, x1, y0 = FINGER_MASK
    mask[y0:, x0:x1] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) >= min_area]
    return cnts, mask


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("dry", "real"), default="real")
    ap.add_argument("--port")
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--view-capture", default="08")
    ap.add_argument("--dx-mm", type=float, default=10.0, help="world x correction at this view pose")
    ap.add_argument("--dy-mm", type=float, default=0.0)
    ap.add_argument("--sushi-z-mm", type=float, default=18.0, help="blob height above the belt for the ray")
    ap.add_argument("--open-mm", type=float, default=45.0, help="finger gap while approaching")
    ap.add_argument("--grasp-z-mm", type=float, default=15.0, help="pad centre above the belt when closing")
    ap.add_argument("--close-mm-s", type=float, default=10.0, help="finger gap closing speed")
    ap.add_argument("--block-deg", type=float, default=3.0, help="gripper lag that means contact")
    ap.add_argument("--squeeze-deg", type=float, default=2.0, help="hold target this far past contact")
    ap.add_argument("--min-gap-mm", type=float, default=8.0, help="stop closing here even without contact")
    ap.add_argument("--lift-mm", type=float, default=80.0)
    ap.add_argument("--speed", type=float, default=20.0, help="deg/s for the big moves")
    ap.add_argument("--hsv-lo", default="18,80,120")
    ap.add_argument("--hsv-hi", default="40,255,255")
    args = ap.parse_args()

    m = mapping.load()
    sc = json.loads((HERE / "real_scene.json").read_text(encoding="utf-8"))
    belt_z = sc["belt_height_m"]
    intr = json.loads((HERE / "camera_wrist_intrinsics.json").read_text(encoding="utf-8"))
    K, dist = np.array(intr["K"]), np.array(intr["dist"])
    X = np.array(json.loads((HERE / "camera_wrist_extrinsics.json").read_text(encoding="utf-8"))["T_link6_cam_opencv"])
    caps = json.loads((HERE / "handeye_captures.json").read_text(encoding="utf-8"))["captures"]
    cap = next(c for c in caps if c["image"] == f"capture_{args.view_capture.zfill(2)}.png")
    g_open = gap_to_sim(args.open_mm)
    view = mapping.real_to_sim(cap["cello_deg"], m)
    view[6] = g_open

    from omakase.env import SushiEnv
    from omakase.expert import IK, grasp_R
    ik = IK(SushiEnv(render=False, cameras=()))
    arm = Arm()

    backend = RealCello(args.port, dry_run=args.backend == "dry")
    guard = WorkspaceGuard()
    limits = Limits.build(backend.calibration, m).including(backend.start_pose)
    layer = CommandLayer(m, limits, guard)
    monitor = Monitor(limits.bounds, track_limit_deg=1e9 if args.backend == "dry" else 20.0)
    run = Runner(backend, layer, monitor, realtime=True, log_name=f"grasp_static_{args.backend}")

    def ask(text):
        if args.backend == "real":
            input(text + " (Enter; Ctrl+C aborts) ")

    def hold(cmd, seconds, phase="hold"):
        for _ in range(int(seconds * FPS)):
            run.step(cmd, phase)

    try:
        run.start()
        ask("move to the view pose")
        run.move_to(view, speed_deg_s=args.speed)
        hold(view, 1.0, "settle")

        # ---- detect
        q_view = backend.read()[0]
        img = grab(args.camera)
        layer.reset(layer.last)
        cnts, mask = find_yellow(img, [int(v) for v in args.hsv_lo.split(",")],
                                 [int(v) for v in args.hsv_hi.split(",")])
        T = arm.link6(q_view, m) @ X
        o, Rcw = T[:3, 3], T[:3, :3]
        z_ray = belt_z + args.sushi_z_mm / 1000

        def to_plane(uv):
            r = cv2.undistortPoints(np.array(uv, float).reshape(1, 1, 2), K, dist).ravel()
            d = Rcw @ np.r_[r, 1.0]
            return o + (z_ray - o[2]) / d[2] * d

        cands = []
        for c in cnts:
            (cx, cy), (w, h), ang = cv2.minAreaRect(c)
            p = to_plane((cx, cy))
            if abs(p[0] - sc["belt_centerline_x_m"]) < sc["belt_width_m"] / 2 + 0.02:
                cands.append((cv2.contourArea(c), c, (cx, cy), p))
        view_img = img.copy()
        cv2.drawContours(view_img, [c for _, c, _, _ in cands], -1, (0, 0, 255), 2)
        out = HERE / "renders" / f"grasp_static_{time.strftime('%H%M%S')}.png"
        cv2.imwrite(str(out), view_img)
        cv2.imwrite(str(out.with_name(out.stem + "_mask.png")), mask)
        print("image:", out)
        if not cands:
            raise RuntimeError("no yellow blob on the belt (check the image / --hsv-lo --hsv-hi)")
        _, c, (cx, cy), p = max(cands, key=lambda t: t[0])
        # long axis in world: project the min-area rectangle corners to the plane
        box = cv2.boxPoints(cv2.minAreaRect(c))
        P = np.array([to_plane(b) for b in box])
        e1, e2 = P[1] - P[0], P[2] - P[1]
        long_ax = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
        dims = sorted([np.linalg.norm(e1) * 1000, np.linalg.norm(e2) * 1000])
        sushi_yaw = math.atan2(long_ax[1], long_ax[0])
        close_yaw = math.remainder(sushi_yaw + math.pi / 2, math.pi)          # across the width
        close_yaw = min((close_yaw - math.pi, close_yaw, close_yaw + math.pi), key=lambda a: abs(a + math.pi / 4))
        target = np.array([p[0] + args.dx_mm / 1000, p[1] + args.dy_mm / 1000])
        print(f"sushi: blob at px ({cx:.0f}, {cy:.0f}), plane point {np.round(p[:2] * 1000, 1)} mm, "
              f"footprint ~{dims[1]:.0f} x {dims[0]:.0f} mm, long axis {math.degrees(sushi_yaw):.0f} deg")
        print(f"grasp target {np.round(target * 1000, 1)} mm (after correction), "
              f"fingers close along {math.degrees(close_yaw):.0f} deg")

        # ---- plan
        R = grasp_R(close_yaw)
        seeds = [np.deg2rad([0, 7, 23, 0, 60, 40]), np.deg2rad(mapping.real_to_sim(q_view, m)[:6])]

        def solve(z, grip):
            pos = np.array([target[0], target[1], belt_z + z])
            best = min((ik.solve(s, pos, R, iters=400) for s in seeds), key=lambda r: r[1])
            if best[1] > 1e-3:
                raise RuntimeError(f"IK failed at {np.round(pos * 1000)} mm")
            seeds.insert(0, best[0])
            return list(np.rad2deg(best[0])) + [grip]

        above = solve(args.lift_mm / 1000 + 0.03, g_open)
        down = solve(args.grasp_z_mm / 1000, g_open)
        for name, q in (("above", above), ("down", down)):
            print(f"{name}: {np.round(q, 1).tolist()}  clearance {guard.margin(q[:6])[0] * 1000:.0f} mm")

        # ---- approach
        ask("open and move above the sushi")
        run.move_to(above, speed_deg_s=args.speed)
        ask("descend to the grasp height")
        run.move_to(down, speed_deg_s=args.speed * 0.5)
        hold(down, 0.5, "settle")

        # ---- close until blocked
        ask("close the gripper")
        cmd = list(down)
        g_min = gap_to_sim(args.min_gap_mm)
        rate = args.close_mm_s / 2 / 25.0 * 100.0 / FPS                       # sim units per tick
        contact = None
        while cmd[6] < g_min:
            cmd[6] = min(g_min, cmd[6] + rate)
            real = run.step(cmd, "close")
            lag = real[6] - layer.last[6]                                       # measured - target, deg
            if lag > args.block_deg:
                contact = real[6]
                break
        if contact is None:
            hold(cmd, 0.5, "close")
            print(f"no contact detected down to {args.min_gap_mm} mm gap (missed?)")
        else:
            gap = (contact - 1.4) * 0.641
            print(f"contact: gripper {contact:.1f} deg (~{gap:.1f} mm gap)")
            hold_real = contact - args.squeeze_deg
            cmd[6] = mapping.real_to_sim([0] * 6 + [hold_real], m)[6]
        hold(cmd, 0.4, "squeeze")

        # ---- lift, hold, put back
        up = list(above); up[6] = cmd[6]
        run.move_to(up, speed_deg_s=args.speed * 0.6)
        hold(up, 2.0, "lifted")
        ask("put it back down")
        back_hi = solve(args.grasp_z_mm / 1000 + 0.005, cmd[6])
        run.move_to(back_hi, speed_deg_s=args.speed * 0.5)
        opened = list(back_hi); opened[6] = g_open
        run.move_to(opened, speed_deg_s=args.speed)
        run.move_to(above, speed_deg_s=args.speed)
        print("done.")
    except Stop as e:
        print("STOPPED:", e)
    except KeyboardInterrupt:
        print("aborted by user; the servos hold the last target")
    finally:
        print("log:", run.save())
        backend.close()


if __name__ == "__main__":
    main()

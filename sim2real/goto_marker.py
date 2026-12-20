"""End-to-end accuracy check: wrist camera sees the ArUco marker -> world position -> TCP goes there.

The script first moves to the pose of a hand-eye capture where the camera saw the marker
(--view-capture, default 08; pass '' to start from wherever the arm is). Then it:
  1. reads the arm pose, detects the marker over ~15 frames, checks the arm did not move
  2. marker centre in world = FK(link6) * T_link6_cam (hand-eye) * solvePnP
  3. IK: gripper pointing down, TCP above the marker; slow move to +80 mm, then down to +hover
  4. waits for Enter (measure the offset between the finger centre and the marker centre),
     then goes back up to +80 mm

  $py goto_marker.py --marker-id 1 --marker-mm 38.27                  # real arm
  $py goto_marker.py --marker-id 1 --marker-mm 38.27 --backend dry    # detect + plan only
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
from runner import Runner, Stop  # noqa: E402
from solve_handeye import Arm  # noqa: E402


def detect_marker(cam_index, marker_id, marker_mm, K, dist, frames=15):
    """Median marker pose in the camera frame (4x4, m) over several frames, plus the last image."""
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"camera {cam_index} not available")
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                  cv2.aruco.DetectorParameters())
    s = marker_mm / 1000 / 2
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)
    poses, img = [], None
    try:
        for _ in range(10):          # exposure settle
            cap.read()
        tries = 0
        while len(poses) < frames and tries < frames * 4:
            tries += 1
            ok, img = cap.read()
            if not ok:
                continue
            corners, ids, _ = det.detectMarkers(img)
            if ids is None or marker_id not in ids.ravel():
                continue
            c = corners[list(ids.ravel()).index(marker_id)].reshape(4, 2).astype(np.float64)
            ok, rvec, tvec = cv2.solvePnP(obj, c, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                T = np.eye(4)
                T[:3, :3] = cv2.Rodrigues(rvec)[0]
                T[:3, 3] = tvec.ravel()
                poses.append(T)
                cv2.aruco.drawDetectedMarkers(img, corners, ids)
    finally:
        cap.release()
    if len(poses) < 5:
        raise RuntimeError(f"marker id {marker_id} seen in only {len(poses)} frames")
    return poses, img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--marker-id", type=int, default=1)
    ap.add_argument("--marker-mm", type=float, required=True)
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--backend", choices=("dry", "real"), default="real")
    ap.add_argument("--port")
    ap.add_argument("--hover-mm", type=float, default=25.0,
                    help="final TCP (pad centre) height above the marker; pads reach 10 mm below the TCP")
    ap.add_argument("--yaw-deg", type=float, default=-45.0, help="finger closing direction in world")
    ap.add_argument("--grip", type=float, default=80.0, help="sim gripper 0..100 during the move (80 = ~12 mm gap)")
    ap.add_argument("--speed", type=float, default=15.0, help="deg/s")
    ap.add_argument("--view-capture", default="08",
                    help="first move to the pose of this hand-eye capture (marker in view); '' = stay put")
    args = ap.parse_args()

    intr = json.loads((HERE / "camera_wrist_intrinsics.json").read_text(encoding="utf-8"))
    K, dist = np.array(intr["K"]), np.array(intr["dist"])
    ext = json.loads((HERE / "camera_wrist_extrinsics.json").read_text(encoding="utf-8"))
    X = np.array(ext["T_link6_cam_opencv"])
    m = mapping.load()

    backend = RealCello(args.port, dry_run=args.backend == "dry")
    guard = WorkspaceGuard()
    limits = Limits.build(backend.calibration, m).including(backend.start_pose)
    layer = CommandLayer(m, limits, guard)
    monitor = Monitor(limits.bounds, track_limit_deg=1e9 if args.backend == "dry" else 20.0)
    run = Runner(backend, layer, monitor, realtime=True, log_name=f"goto_marker_{args.backend}")
    try:
        run.start()
        if args.view_capture:
            caps = json.loads((HERE / "handeye_captures.json").read_text(encoding="utf-8"))["captures"]
            cap = next(c for c in caps if c["image"] == f"capture_{args.view_capture.zfill(2)}.png")
            view = mapping.real_to_sim(cap["cello_deg"], m)
            view[6] = args.grip
            print(f"view pose = hand-eye capture {args.view_capture}: {np.round(cap['cello_deg'], 1).tolist()}")
            if args.backend == "real":
                input("press Enter to move to the view pose (Ctrl+C to abort) ")
            run.move_to(view, speed_deg_s=args.speed)
            for _ in range(30):                     # hold ~1 s so the arm settles
                run.step(view, "settle")

        before = backend.read()[0]
        poses, img = detect_marker(args.camera, args.marker_id, args.marker_mm, K, dist)
        after = backend.read()[0]
        moved = max(abs(a - b) for a, b in zip(before[:6], after[:6]))
        if moved > 0.3:
            raise RuntimeError(f"arm moved {moved:.2f} deg during detection")
        run.layer.reset(run.layer.last)             # detection paused the loop; keep the last target
        arm = Arm()
        Tw6 = arm.link6(after, m)
        pts = np.array([(Tw6 @ X @ T)[:3, 3] for T in poses])
        p = np.median(pts, 0)
        spread = np.ptp(pts, 0) * 1000
        dist_cam = np.linalg.norm(np.median([T[:3, 3] for T in poses], 0)) * 1000
        out = HERE / "renders" / f"goto_marker_{time.strftime('%H%M%S')}.png"
        cv2.imwrite(str(out), img)
        print(f"marker centre in world: {np.round(p * 1000, 1)} mm (spread {np.round(spread, 1)} mm over "
              f"{len(pts)} frames, camera distance {dist_cam:.0f} mm)")
        ref = np.array(ext["T_world_marker"])[:3, 3] * 1000
        print(f"hand-eye solve put it at {np.round(ref, 1)} mm (differs if the marker was moved)")
        print("image:", out)

        from omakase.env import SushiEnv
        from omakase.expert import IK, grasp_R
        env = SushiEnv(render=False, cameras=())
        ik = IK(env)
        R = grasp_R(math.radians(args.yaw_deg))
        seeds = [np.deg2rad([0, 7, 23, 0, 60, 40]), np.deg2rad(mapping.real_to_sim(after, m)[:6])]

        def solve(pos):
            best = min((ik.solve(s, pos, R, iters=400) for s in seeds), key=lambda r: r[1])
            if best[1] > 1e-3:
                raise RuntimeError(f"IK failed for {np.round(pos * 1000)} mm (err {best[1] * 1000:.1f} mm)")
            seeds.insert(0, best[0])
            return list(np.rad2deg(best[0])) + [args.grip]

        above = solve(p + [0, 0, 0.080])
        touch = solve(p + [0, 0, args.hover_mm / 1000])
        print("above (sim deg):", np.round(above, 1).tolist())
        print("touch (sim deg):", np.round(touch, 1).tolist())
        for name, q in (("above", above), ("touch", touch)):
            mg, what = guard.margin(q[:6])
            print(f"guard {name}: clearance {mg * 1000:.0f} mm ({what})")

        if args.backend == "real":
            input("press Enter to move above the marker (Ctrl+C to abort) ")
        run.move_to(above, speed_deg_s=args.speed)
        run.move_to(touch, speed_deg_s=args.speed * 0.6)
        final = backend.read()[0]
        tcp = guard.fk(mapping.real_to_sim(final, m)[:6])
        print(f"TCP from measured joints: {np.round(tcp * 1000, 1)} mm; "
              f"target {np.round((p + [0, 0, args.hover_mm / 1000]) * 1000, 1)} mm")
        if args.backend == "real":
            input("measure the finger centre vs the marker centre, then press Enter to go back up ")
        run.move_to(above, speed_deg_s=args.speed)
    except Stop as e:
        print("STOPPED:", e)
    except KeyboardInterrupt:
        print("aborted by user; the servos hold the last target")
    finally:
        print("log:", run.save())
        backend.close()

if __name__ == "__main__":
    main()

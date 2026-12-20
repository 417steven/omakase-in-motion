"""Fixed front camera extrinsics from one ChArUco board lying flat at a measured spot.

1. Preview: lay the board (charuco_A4_7x5_35mm.pdf) face up on the table in view, then
       python calibrate_front_extrinsics.py --preview
   It saves renders/front_extr_preview.png with the board origin (white dot) and axes drawn:
   red = board x, green = board y. Turn the board so red points along the belt flow (+y world)
   and green points away from the arm (+x world); that is --yaw-deg 90 (the default).
2. Measure the white-dot corner with a ruler: x forward from the base centre, y to the arm's
   left (+y), both in mm. The board surface height is --z-mm (table = -30, belt top = 42).
3. Solve:
       python calibrate_front_extrinsics.py --origin-mm 180 -150
   Writes camera_front_extrinsics.json and renders/front_extr_check.png (belt edges and the
   sim pick zone reprojected), and prints how far the camera is from the sim front camera.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
W, H = 640, 480
NX, NY, SQUARE_MM, MARKER_MM = 7, 5, 35.0, 26.0

# sim front camera (omakase/scene.py): pos and look-at target, mm; vertical fov, deg
SIM_POS = np.array([80.0, -320.0, 420.0])
SIM_LOOK = np.array([260.0, -60.0, 45.0])
SIM_FOVY = 55.0
FLIPS = {"none": None, "h": 1, "v": 0, "hv": -1}


def make_board(square_mm):
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard((NX, NY), square_mm, MARKER_MM * square_mm / SQUARE_MM, dic)
    return board, cv2.aruco.CharucoDetector(board)


def grab(camera, n):
    cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    if not cap.isOpened():
        raise SystemExit(f"camera {camera} not available")
    for _ in range(15):
        cap.read()
    frames = []
    for _ in range(n):
        ok, f = cap.read()
        if ok:
            frames.append(f)
        time.sleep(0.03)
    cap.release()
    if not frames:
        raise SystemExit("no frames")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def board_to_world(origin_mm, z_mm, yaw_deg):
    """board frame (x, y on the paper, z into the paper) -> world, for a face-up board"""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    R = np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])   # columns: x_b, y_b, z_b
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [origin_mm[0], origin_mm[1], z_mm]
    return T


def project(pts_w, T_wc, K, dist):
    T_cw = np.linalg.inv(T_wc)
    rvec, _ = cv2.Rodrigues(T_cw[:3, :3])
    p, _ = cv2.projectPoints(np.asarray(pts_w, np.float64), rvec, T_cw[:3, 3], K, dist)
    pc = (T_cw[:3, :3] @ np.asarray(pts_w, np.float64).T).T + T_cw[:3, 3]
    return p.reshape(-1, 2), pc[:, 2] > 0


def draw_polyline(img, pts_w, T_wc, K, dist, color, n=40):
    pts_w = np.asarray(pts_w, np.float64)
    dense = np.concatenate([np.linspace(a, b, n) for a, b in zip(pts_w[:-1], pts_w[1:])])
    p, front = project(dense, T_wc, K, dist)
    for a, b, fa, fb in zip(p[:-1], p[1:], front[:-1], front[1:]):
        if fa and fb:
            cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), color, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=2)
    ap.add_argument("--intrinsics", default="camera_front_intrinsics.json")
    ap.add_argument("--square-mm", type=float, default=SQUARE_MM, help="measured printed square size")
    ap.add_argument("--preview", action="store_true", help="only show the board origin and axes")
    ap.add_argument("--origin-mm", type=float, nargs=2, help="world x y of the board origin corner")
    ap.add_argument("--z-mm", type=float, default=-30.0, help="board surface height (table -30, belt 42)")
    ap.add_argument("--yaw-deg", type=float, default=90.0, help="world angle of the board x axis")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--image", help="use a saved image instead of the camera")
    args = ap.parse_args()

    intr = json.loads((HERE / args.intrinsics).read_text())
    K, dist = np.array(intr["K"]), np.array(intr["dist"])
    board, det = make_board(args.square_mm)
    flip = intr.get("flip", "none")
    img = cv2.imread(args.image) if args.image else grab(args.camera, args.frames)
    if not args.image and FLIPS[flip] is not None:
        img = cv2.flip(img, FLIPS[flip])
        print(f"flip '{flip}' from {args.intrinsics}")
    corners, ids, _, _ = det.detectBoard(img)
    if ids is None or len(ids) < 6:
        cv2.imwrite(str(HERE / "renders" / "front_extr_fail.png"), img)
        raise SystemExit(f"board not found ({0 if ids is None else len(ids)} corners); image saved")
    obj, pix = board.matchImagePoints(corners, ids)
    ok, rvec, tvec = cv2.solvePnP(obj, pix, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pix.reshape(-1, 2)) ** 2, axis=1))))
    out = img.copy()
    for q in pix.reshape(-1, 2):
        cv2.circle(out, tuple(np.round(q).astype(int)), 3, (0, 255, 0), -1)
    cv2.drawFrameAxes(out, K, dist, rvec, tvec, 3 * args.square_mm, 3)
    o, _ = cv2.projectPoints(np.zeros((1, 3)), rvec, tvec, K, dist)
    cv2.circle(out, tuple(np.round(o.reshape(2)).astype(int)), 8, (255, 255, 255), -1)
    print(f"board: {len(ids)} corners, reprojection RMS {rms:.2f} px, "
          f"distance {np.linalg.norm(tvec):.0f} mm")

    if args.preview or args.origin_mm is None:
        p = HERE / "renders" / "front_extr_preview.png"
        cv2.imwrite(str(p), out)
        print("preview:", p)
        print("white dot = board origin; red = board x (should point along +y world), "
              "green = board y (should point away from the arm)")
        return

    T_cb = np.eye(4)
    T_cb[:3, :3], _ = cv2.Rodrigues(rvec)
    T_cb[:3, 3] = tvec.reshape(3)
    T_wc = board_to_world(args.origin_mm, args.z_mm, args.yaw_deg) @ np.linalg.inv(T_cb)
    pos, look = T_wc[:3, 3], T_wc[:3, 2]
    fovy = math.degrees(2 * math.atan(H / 2 / K[1, 1]))

    sim_dir = (SIM_LOOK - SIM_POS) / np.linalg.norm(SIM_LOOK - SIM_POS)
    ang = math.degrees(math.acos(np.clip(look @ sim_dir, -1, 1)))
    # where the optical axis hits the belt top plane
    hit = pos + look * (42.0 - pos[2]) / look[2] if look[2] < -1e-6 else None
    print(f"camera position (world, mm): {np.round(pos, 1)}   sim {SIM_POS}   diff {np.round(pos - SIM_POS, 1)}")
    print(f"look direction: {np.round(look, 3)}   sim {np.round(sim_dir, 3)}   angle {ang:.1f} deg")
    if hit is not None:
        print(f"optical axis hits the belt plane at {np.round(hit[:2], 1)} mm (sim aims at {SIM_LOOK[:2]})")
    print(f"vertical fov {fovy:.1f} deg (sim {SIM_FOVY})")
    print("sim randomization during training: position +-20..30 mm, rotation +-3..5 deg, fov +-5 deg")

    sc = json.loads((HERE / "real_scene.json").read_text())
    bx, bw, bz = 1000 * sc["belt_centerline_x_m"], 1000 * sc["belt_width_m"], 1000 * sc["belt_height_m"]
    y0 = 1000 * sc.get("belt_upstream_end_y_m", -0.35)
    y1 = 1000 * sc.get("belt_downstream_end_y_m", 0.35)
    belt = [(bx - bw / 2, y0, bz), (bx - bw / 2, y1, bz), (bx + bw / 2, y1, bz), (bx + bw / 2, y0, bz),
            (bx - bw / 2, y0, bz)]
    draw_polyline(out, belt, T_wc, K, dist, (0, 255, 255))
    zone = [(250, -250, 42), (350, -250, 42), (350, 50, 42), (250, 50, 42), (250, -250, 42)]
    draw_polyline(out, zone, T_wc, K, dist, (255, 0, 255))
    p, f = project([(0, 0, 0)], T_wc, K, dist)
    if f[0] and 0 <= p[0, 0] < W and 0 <= p[0, 1] < H:
        cv2.drawMarker(out, tuple(np.round(p[0]).astype(int)), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
    chk = HERE / "renders" / "front_extr_check.png"
    cv2.imwrite(str(chk), out)
    print("check image:", chk, "(yellow = belt edges at z 42, magenta = tracking zone y -250..50)")

    res = {
        "camera_index": args.camera,
        "flip": flip,
        "measured": time.strftime("%Y-%m-%d %H:%M"),
        "T_world_cam": T_wc.tolist(),
        "position_mm": pos.tolist(),
        "look_dir": look.tolist(),
        "fovy_deg": fovy,
        "board": {"origin_mm": args.origin_mm, "z_mm": args.z_mm, "yaw_deg": args.yaw_deg,
                  "square_mm": args.square_mm, "corners": int(len(ids)), "rms_px": rms},
        "vs_sim": {"position_diff_mm": (pos - SIM_POS).tolist(), "angle_deg": ang},
    }
    (HERE / "camera_front_extrinsics.json").write_text(json.dumps(res, indent=2))
    print("saved camera_front_extrinsics.json")


if __name__ == "__main__":
    main()

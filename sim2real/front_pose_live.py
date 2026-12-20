"""Live front-camera pose vs. the sim front camera, for adjusting the mount by hand.

Leave the ChArUco board exactly where it was measured (same --origin-mm / --z-mm as for
calibrate_front_extrinsics.py), then move the camera while watching the numbers: every frame
the camera pose is solved from the board and compared with the sim camera.

    ..\\.venv-starai\\Scripts\\python.exe front_pose_live.py --origin-mm 237.2 -133.7 --z-mm 46

Keys: s = save snapshot, q / Esc = quit. When everything is green, run
calibrate_front_extrinsics.py once more to store the final pose.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

import calibrate_front_extrinsics as C

POS_TOL_MM, ANG_TOL_DEG = 20.0, 3.0


def pan_tilt(d):
    return math.degrees(math.atan2(d[1], d[0])), math.degrees(math.asin(-d[2]))


def advice(pos, look):
    """plain instructions, in the order: height, position, then aim"""
    sim_dir = (C.SIM_LOOK - C.SIM_POS) / np.linalg.norm(C.SIM_LOOK - C.SIM_POS)
    p_now, t_now = pan_tilt(look)
    p_sim, t_sim = pan_tilt(sim_dir)
    d = pos - C.SIM_POS
    lines = []
    ok = lambda v, tol: abs(v) <= tol
    lines.append((f"height {d[2]:+.0f} mm -> " + ("ok" if ok(d[2], POS_TOL_MM) else
                  f"move {'DOWN' if d[2] > 0 else 'UP'} {abs(d[2]) / 10:.1f} cm"), ok(d[2], POS_TOL_MM)))
    lines.append((f"along belt {d[1]:+.0f} mm -> " + ("ok" if ok(d[1], POS_TOL_MM) else
                  f"move {'UPSTREAM (toward the belt start)' if d[1] > 0 else 'DOWNSTREAM'} {abs(d[1]) / 10:.1f} cm"),
                  ok(d[1], POS_TOL_MM)))
    lines.append((f"toward belt {d[0]:+.0f} mm -> " + ("ok" if ok(d[0], POS_TOL_MM) else
                  f"move {'AWAY from the belt' if d[0] > 0 else 'TOWARD the belt'} {abs(d[0]) / 10:.1f} cm"),
                  ok(d[0], POS_TOL_MM)))
    dt = t_now - t_sim
    lines.append((f"tilt {t_now:.1f} (sim {t_sim:.1f}) -> " + ("ok" if ok(dt, ANG_TOL_DEG) else
                  f"tilt {'UP' if dt > 0 else 'DOWN'} {abs(dt):.1f} deg"), ok(dt, ANG_TOL_DEG)))
    dp = (p_now - p_sim + 180) % 360 - 180
    lines.append((f"pan {p_now:.1f} (sim {p_sim:.1f}) -> " + ("ok" if ok(dp, ANG_TOL_DEG) else
                  f"turn {'RIGHT' if dp > 0 else 'LEFT'} {abs(dp):.1f} deg"),
                  ok(dp, ANG_TOL_DEG)))
    ang = math.degrees(math.acos(np.clip(look @ sim_dir, -1, 1)))
    lines.append((f"total angle {ang:.1f} deg, aim point on belt "
                  + (f"{np.round((pos + look * (42.0 - pos[2]) / look[2])[:2]).astype(int)} (sim {C.SIM_LOOK[:2].astype(int)})"
                     if look[2] < 0 else "n/a"), ang <= ANG_TOL_DEG + 1))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=2)
    ap.add_argument("--intrinsics", default="camera_front_intrinsics.json")
    ap.add_argument("--square-mm", type=float, default=C.SQUARE_MM)
    ap.add_argument("--origin-mm", type=float, nargs=2, required=True)
    ap.add_argument("--z-mm", type=float, default=-30.0)
    ap.add_argument("--yaw-deg", type=float, default=90.0)
    args = ap.parse_args()

    intr = json.loads((C.HERE / args.intrinsics).read_text())
    K, dist = np.array(intr["K"]), np.array(intr["dist"])
    board, det = C.make_board(args.square_mm)
    T_wb = C.board_to_world(args.origin_mm, args.z_mm, args.yaw_deg)
    sc = json.loads((C.HERE / "real_scene.json").read_text())
    y0, y1 = 1000 * sc.get("belt_upstream_end_y_m", -0.35), 1000 * sc.get("belt_downstream_end_y_m", 0.35)
    belt = [(250, y0, 42), (250, y1, 42), (350, y1, 42), (350, y0, 42), (250, y0, 42)]
    # where the sim camera sees the pick zone: projected with the sim pose and this lens
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.H)
    if not cap.isOpened():
        raise SystemExit(f"camera {args.camera} not available")

    z = C.SIM_LOOK - C.SIM_POS
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    T_sim = np.eye(4)
    T_sim[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T_sim[:3, 3] = C.SIM_POS

    root = tk.Tk()
    root.title("front camera pose vs sim")
    label = tk.Label(root)
    label.pack()
    rows = [tk.Label(root, anchor="w", font=("Consolas", 12)) for _ in range(7)]
    for r in rows:
        r.pack(fill="x")
    state = {"last": None, "hist": []}

    def key(ev):
        k = ev.keysym.lower()
        if k == "s" and state["last"] is not None:
            p = C.HERE / "renders" / f"front_pose_{time.strftime('%H%M%S')}.png"
            cv2.imwrite(str(p), state["last"])
            rows[-1].config(text=f"saved {p.name}")
        elif k in ("q", "escape"):
            root.destroy()

    def tick():
        ok, frame = cap.read()
        if ok:
            out = frame.copy()
            # green = where the belt would appear from the sim camera pose (target)
            C.draw_polyline(out, belt, T_sim, K, dist, (0, 200, 0))
            corners, ids, _, _ = det.detectBoard(frame)
            if ids is not None and len(ids) >= 6:
                obj, pix = board.matchImagePoints(corners, ids)
                okp, rvec, tvec = cv2.solvePnP(obj, pix, K, dist)
                T_cb = np.eye(4)
                T_cb[:3, :3], _ = cv2.Rodrigues(rvec)
                T_cb[:3, 3] = tvec.reshape(3)
                T_wc = T_wb @ np.linalg.inv(T_cb)
                state["hist"] = (state["hist"] + [T_wc])[-8:]
                T_avg = np.mean(state["hist"], axis=0)
                u, _, vt = np.linalg.svd(T_avg[:3, :3])
                T_avg[:3, :3] = u @ vt
                C.draw_polyline(out, belt, T_avg, K, dist, (0, 255, 255))
                for r, (text, good) in zip(rows, advice(T_avg[:3, 3], T_avg[:3, 2])):
                    r.config(text=text, fg="green" if good else "red")
                rows[-1].config(text=f"board {len(ids)} corners   yellow = belt seen now, green = belt as the sim camera sees it")
            else:
                state["hist"] = []
                rows[0].config(text="board not visible: keep the whole board in view", fg="red")
            state["last"] = out
            img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)))
            label.configure(image=img)
            label.image = img
        root.after(60, tick)

    root.bind("<Key>", key)
    tick()
    root.mainloop()
    cap.release()


if __name__ == "__main__":
    main()

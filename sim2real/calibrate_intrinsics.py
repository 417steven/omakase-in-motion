"""Camera intrinsic calibration with the ChArUco board (charuco_A4_7x5_35mm.pdf).

Live view shows detected board corners. Press space to keep a frame (needs >= 12 corners),
c to calibrate and save, q to quit. Aim for 20-30 frames that cover the whole image,
especially the corners and edges, at different tilts (up to ~45 deg) and distances.

    ..\\.venv-starai\\Scripts\\python.exe calibrate_intrinsics.py --camera 1 --square-mm 35.0
    ..\\.venv-starai\\Scripts\\python.exe calibrate_intrinsics.py --camera 1 --square-mm 35.0 --from-saved
"""
from __future__ import annotations

import argparse
import json
import time
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk

HERE = Path(__file__).resolve().parent
W, H = 640, 480
NX, NY, SQUARE_MM, MARKER_MM = 7, 5, 35.0, 26.0
MIN_CORNERS = 12
FLIPS = {"none": None, "h": 1, "v": 0, "hv": -1}


def make_board(square_mm: float):
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    marker_mm = MARKER_MM * square_mm / SQUARE_MM      # printer scaling applies to both
    board = cv2.aruco.CharucoBoard((NX, NY), square_mm / 1000, marker_mm / 1000, dic)
    return board, cv2.aruco.CharucoDetector(board)


def solve(corners_list, ids_list, board, drop_px=1.0):
    """cv2.calibrateCamera on ChArUco corners; drops frames whose RMS error exceeds drop_px once."""
    obj, img = [], []
    for c, i in zip(corners_list, ids_list):
        o, p = board.matchImagePoints(c, i)
        if o is not None and len(o) >= 6:
            obj.append(o.astype(np.float32))
            img.append(p.astype(np.float32))
    flags = 0
    rms, K, dist, rv, tv = cv2.calibrateCamera(obj, img, (W, H), None, None, flags=flags)
    per = []
    for o, p, r, t in zip(obj, img, rv, tv):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        per.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - p.reshape(-1, 2)) ** 2, 1)))))
    keep = [k for k, e in enumerate(per) if e <= drop_px]
    dropped = len(per) - len(keep)
    if dropped and len(keep) >= 10:
        obj = [obj[k] for k in keep]
        img = [img[k] for k in keep]
        rms, K, dist, rv, tv = cv2.calibrateCamera(obj, img, (W, H), None, None, flags=flags)
    return rms, K, dist, len(obj), dropped, per


def solve_and_save(corners_list, ids_list, board, args):
    rms, K, dist, used, dropped, per = solve(corners_list, ids_list, board)
    hfov = 2 * np.degrees(np.arctan(W / (2 * K[0, 0])))
    vfov = 2 * np.degrees(np.arctan(H / (2 * K[1, 1])))
    result = {"camera_index": args.camera, "flip": getattr(args, "flip", "none"),
              "image_size": [W, H], "rms_px": float(rms),
              "K": K.tolist(), "dist": dist.ravel().tolist(), "frames_used": used, "frames_dropped": dropped,
              "per_frame_rms_px": [round(e, 3) for e in per],
              "square_mm": args.square_mm, "hfov_deg": float(hfov), "vfov_deg": float(vfov),
              "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    path = HERE / f"camera_{args.name}_intrinsics.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    msg = (f"saved {path.name}: rms {rms:.3f} px, {used} frames ({dropped} dropped), "
           f"hfov {hfov:.1f} / vfov {vfov:.1f} deg (sim wrist vfov 75)")
    print(msg)
    return msg


def from_saved(args):
    board, detector = make_board(args.square_mm)
    corners_list, ids_list = [], []
    for f in sorted((HERE / "calib" / args.name).glob("frame_*.png")):
        c, i, _, _ = detector.detectBoard(cv2.imread(str(f)))
        if c is not None and len(c) >= MIN_CORNERS:
            corners_list.append(c)
            ids_list.append(i)
    print(f"{len(corners_list)} usable saved frames")
    solve_and_save(corners_list, ids_list, board, args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, required=True)
    ap.add_argument("--square-mm", type=float, default=SQUARE_MM, help="measured printed square size")
    ap.add_argument("--name", default="wrist", help="output: camera_<name>_intrinsics.json")
    ap.add_argument("--flip", choices=FLIPS, default="none",
                    help="flip each frame first (h mirror, v upside down, hv 180); use the same flip everywhere")
    ap.add_argument("--from-saved", action="store_true", help="recompute from calib/<name>/frame_*.png")
    args = ap.parse_args()
    if args.from_saved:
        from_saved(args)
        return

    board, detector = make_board(args.square_mm)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    if not cap.isOpened():
        raise SystemExit(f"camera {args.camera} not available")

    kept_corners, kept_ids = [], []
    coverage = np.zeros((H, W), np.uint8)
    state = {"corners": None, "ids": None, "msg": ""}
    out_dir = HERE / "calib" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    root = tk.Tk()
    root.title(f"ChArUco intrinsics, camera {args.camera}")
    label = tk.Label(root)
    label.pack()
    status = tk.Label(root, anchor="w", font=("Consolas", 10))
    status.pack(fill="x")

    def calibrate():
        if len(kept_corners) < 10:
            state["msg"] = "need at least 10 frames"
            return
        state["msg"] = solve_and_save(kept_corners, kept_ids, board, args)

    def key(ev):
        k = ev.keysym.lower()
        if k == "space":
            c, i = state["corners"], state["ids"]
            if c is not None and len(c) >= MIN_CORNERS:
                kept_corners.append(c)
                kept_ids.append(i)
                for p in c.reshape(-1, 2).astype(int):
                    cv2.circle(coverage, tuple(p), 18, 255, -1)
                cv2.imwrite(str(out_dir / f"frame_{len(kept_corners):02d}.png"), state["raw"])
                state["msg"] = f"kept frame {len(kept_corners)}"
            else:
                state["msg"] = f"not enough corners (need {MIN_CORNERS})"
        elif k == "c":
            calibrate()
        elif k in ("q", "escape"):
            root.destroy()

    def tick():
        ok, frame = cap.read()
        if ok:
            frame = cv2.resize(frame, (W, H))
            if FLIPS[args.flip] is not None:
                frame = cv2.flip(frame, FLIPS[args.flip])
            state["raw"] = frame.copy()
            corners, ids, _, _ = detector.detectBoard(frame)
            state["corners"], state["ids"] = corners, ids
            view = frame.copy()
            view[coverage > 0] = (0.7 * view[coverage > 0] + [0, 76, 0]).astype(np.uint8)
            if corners is not None:
                cv2.aruco.drawDetectedCornersCharuco(view, corners, ids, (0, 0, 255))
            photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)))
            label.configure(image=photo)
            label.image = photo
            n = 0 if corners is None else len(corners)
            status.config(text=f"corners {n:2d} | kept {len(kept_corners)} | green = covered | "
                               f"space: keep  c: calibrate  q: quit | {state['msg']}")
        root.after(33, tick)

    root.bind("<Key>", key)
    tick()
    root.mainloop()
    cap.release()


if __name__ == "__main__":
    main()

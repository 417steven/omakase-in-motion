"""Collect wrist-camera / arm-pose pairs for camera-to-link6 calibration.

The Cello joint angles come from the teleop panel's status file (no serial port is opened),
so keep the panel running and move the Cello with the Violin. For each capture:
hold the arm still with the ArUco marker (DICT_4X4_50, --marker-id, on the belt) in view, press space.
The capture is accepted only if the panel status is fresh and the arm is still.

    ..\\.venv-starai\\Scripts\\python.exe capture_handeye.py --camera 1 --marker-mm 38.27 --marker-id 1

Keys: space = capture, d = delete last, q = quit. Aim for 12-20 captures with varied
wrist rotations and viewing angles (not just translations).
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
STATUS = HERE.parent / "hardware-checks" / "panel-status.json"
OUT_DIR = HERE / "calib" / "handeye"
OUT_JSON = HERE / "handeye_captures.json"
W, H = 640, 480
STALE_S = 1.5
STILL_DEG = 0.3


def panel_follower():
    """(angles[7], age_s) from the panel status, or (None, reason)."""
    try:
        st = json.loads(STATUS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, "panel status unreadable"
    if not st.get("connected"):
        return None, "panel not connected"
    age = time.time() - st.get("updated_unix_s", 0)
    if age > STALE_S:
        return None, f"panel status is {age:.1f} s old (is the panel running?)"
    return [float(st["follower"][str(i)]) for i in range(7)], age


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, required=True)
    ap.add_argument("--marker-mm", type=float, required=True, help="measured black square edge")
    ap.add_argument("--marker-id", type=int, default=0, help="DICT_4X4_50 id of the marker on the belt")
    ap.add_argument("--intrinsics", default=str(HERE / "camera_wrist_intrinsics.json"))
    args = ap.parse_args()

    intr = json.loads(Path(args.intrinsics).read_text(encoding="utf-8"))
    K, dist = np.array(intr["K"]), np.array(intr["dist"])
    s = args.marker_mm / 1000 / 2
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float32)  # ArUco corner order
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                       cv2.aruco.DetectorParameters())
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    if not cap.isOpened():
        raise SystemExit(f"camera {args.camera} not available")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else \
        {"marker_mm": args.marker_mm, "marker_id": args.marker_id, "intrinsics": Path(args.intrinsics).name, "captures": []}
    if data["marker_mm"] != args.marker_mm or data["marker_id"] != args.marker_id:
        raise SystemExit(f"{OUT_JSON.name} was recorded with marker id {data['marker_id']}, {data['marker_mm']} mm; "
                         "move it away to restart")
    state = {"corners": None, "raw": None, "msg": ""}

    root = tk.Tk()
    root.title("hand-eye capture")
    label = tk.Label(root)
    label.pack()
    status = tk.Label(root, anchor="w", font=("Consolas", 10))
    status.pack(fill="x")

    def save():
        OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def capture():
        if state["corners"] is None:
            state["msg"] = f"marker id {args.marker_id} not visible"
            return
        a1, info = panel_follower()
        if a1 is None:
            state["msg"] = info
            return
        corners1, frame = state["corners"].copy(), state["raw"].copy()
        root.after(700, lambda: finish(a1, corners1, frame))
        state["msg"] = "hold still..."

    def finish(a1, corners1, frame):
        a2, info = panel_follower()
        if a2 is None:
            state["msg"] = info
            return
        moved = max(abs(x - y) for x, y in zip(a1, a2))
        if moved > STILL_DEG or state["corners"] is None or np.abs(state["corners"] - corners1).max() > 1.5:
            state["msg"] = f"arm or image moved ({moved:.2f} deg); try again"
            return
        ok, rvec, tvec = cv2.solvePnP(obj, corners1, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        k = len(data["captures"]) + 1
        name = f"capture_{k:02d}.png"
        cv2.imwrite(str(OUT_DIR / name), frame)
        data["captures"].append({"image": name, "cello_deg": [round((x + y) / 2, 2) for x, y in zip(a1, a2)],
                                 "corners_px": corners1.reshape(4, 2).round(2).tolist(),
                                 "pnp_rvec": rvec.ravel().tolist(), "pnp_tvec": tvec.ravel().tolist(),
                                 "time": time.strftime("%H:%M:%S")})
        save()
        state["msg"] = f"captured {k}: marker {np.linalg.norm(tvec) * 100:.1f} cm from camera"

    def key(ev):
        k = ev.keysym.lower()
        if k == "space":
            capture()
        elif k == "d" and data["captures"]:
            data["captures"].pop()
            save()
            state["msg"] = f"deleted last; {len(data['captures'])} left"
        elif k in ("q", "escape"):
            root.destroy()

    def tick():
        ok, frame = cap.read()
        if ok:
            frame = cv2.resize(frame, (W, H))
            state["raw"] = frame
            corners, ids, _ = detector.detectMarkers(frame)
            state["corners"] = None
            view = frame.copy()
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(view, corners, ids)
                for c, i in zip(corners, ids.ravel()):
                    if i == args.marker_id:
                        state["corners"] = c.reshape(4, 1, 2).astype(np.float32)
            photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)))
            label.configure(image=photo)
            label.image = photo
            a, info = panel_follower()
            arm = "panel OK" if a is not None else info
            status.config(text=f"marker {'OK' if state['corners'] is not None else '--'} | {arm} | "
                               f"captures {len(data['captures'])} | space: capture  d: delete  q: quit | {state['msg']}")
        root.after(33, tick)

    root.bind("<Key>", key)
    tick()
    root.mainloop()
    cap.release()


if __name__ == "__main__":
    main()

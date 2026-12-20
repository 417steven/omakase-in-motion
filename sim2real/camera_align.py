"""Live camera vs. sim overlay for physically aligning a camera to its sim pose.

Shows the live camera blended with a sim reference image (from render_pose.py --camref).
Move/rotate the real camera until the two views coincide.

    ..\\.venv-starai\\Scripts\\python.exe camera_align.py --camera 1 --ref renders\\camref_wrist_grip_open.png

Keys: space = cycle blend (50% / live only / sim only), e = toggle sim edge overlay, f = cycle flip (none/h/v/hv),
      s = save snapshot to renders\\align_<time>.png, q / Esc = quit.
"""
from __future__ import annotations

import argparse
import time
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk

HERE = Path(__file__).resolve().parent
W, H = 640, 480


def to_4x3(frame: np.ndarray) -> np.ndarray:
    """Center-crop to 4:3 and resize to 640x480 (sim cameras are 4:3)."""
    h, w = frame.shape[:2]
    if w * 3 > h * 4:
        nw = h * 4 // 3
        frame = frame[:, (w - nw) // 2:(w - nw) // 2 + nw]
    elif w * 3 < h * 4:
        nh = w * 3 // 4
        frame = frame[(h - nh) // 2:(h - nh) // 2 + nh]
    return cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)


FLIPS = {"none": None, "h": 1, "v": 0, "hv": -1}


def apply_flip(frame: np.ndarray, flip: str) -> np.ndarray:
    code = FLIPS[flip]
    return frame if code is None else cv2.flip(frame, code)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, required=True)
    ap.add_argument("--ref", required=True, help="sim reference PNG (640x480)")
    ap.add_argument("--flip", choices=FLIPS, default="none",
                    help="flip the live image: h = mirror left-right, v = upside down, hv = rotate 180 (key f cycles)")
    args = ap.parse_args()

    ref = cv2.resize(cv2.cvtColor(cv2.imread(args.ref), cv2.COLOR_BGR2RGB), (W, H))
    edges = cv2.Canny(cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY), 60, 160) > 0
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    if not cap.isOpened():
        raise SystemExit(f"camera {args.camera} not available")

    state = {"mode": 0, "edges": True, "last": None, "flip": args.flip}
    modes = ["blend 50%", "live only", "sim only"]
    root = tk.Tk()
    root.title(f"camera {args.camera} vs {Path(args.ref).name}")
    label = tk.Label(root)
    label.pack()
    status = tk.Label(root, anchor="w", font=("Consolas", 10))
    status.pack(fill="x")

    def key(ev):
        k = ev.keysym.lower()
        if k == "space":
            state["mode"] = (state["mode"] + 1) % 3
        elif k == "e":
            state["edges"] = not state["edges"]
        elif k == "f":
            names = list(FLIPS)
            state["flip"] = names[(names.index(state["flip"]) + 1) % len(names)]
            status.config(text=f"flip: {state['flip']}")
        elif k == "s" and state["last"] is not None:
            out = HERE / "renders" / f"align_{time.strftime('%H%M%S')}.png"
            Image.fromarray(state["last"]).save(out)
            status.config(text=f"saved {out.name}")
        elif k in ("q", "escape"):
            root.destroy()

    def tick():
        ok, frame = cap.read()
        if ok:
            live = cv2.cvtColor(to_4x3(apply_flip(frame, state["flip"])), cv2.COLOR_BGR2RGB)
            mode = state["mode"]
            img = live if mode == 1 else ref.copy() if mode == 2 else cv2.addWeighted(live, 0.5, ref, 0.5, 0)
            if state["edges"] and mode != 2:
                img = img.copy()
                img[edges] = (255, 0, 255)
            cv2.drawMarker(img, (W // 2, H // 2), (0, 255, 0), cv2.MARKER_CROSS, 30, 1)
            state["last"] = img
            photo = ImageTk.PhotoImage(Image.fromarray(img))
            label.configure(image=photo)
            label.image = photo
            if not status.cget("text").startswith("saved"):
                status.config(text=f"{modes[mode]} | edges {'on' if state['edges'] else 'off'} | "
                                   "space: mode  e: edges  s: snapshot  q: quit")
        root.after(33, tick)

    root.bind("<Key>", key)
    tick()
    root.mainloop()
    cap.release()


if __name__ == "__main__":
    main()

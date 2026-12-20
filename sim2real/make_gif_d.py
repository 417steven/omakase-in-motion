"""Report GIF of one policy-D episode from a raw recording of d_real.py (--record-raw).

Front and wrist views side by side, cut from 0.5 s before D takes over to the end of the
episode, with the phase, gripper opening and D's mode written on the frame. The camera frames
and the control log share the monotonic clock (frames.csv 't', ctl.csv 'mono').

    ..\\cello-sushi-sim\\.venv\\Scripts\\python.exe make_gif_d.py D:\\Pendulum-data\\real_rec\\d_20261220_164141 \\
        --episode 1 --out renders\\gif\\d_v3_ep1.gif
"""
from __future__ import annotations

import argparse
import csv
from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

RESULT = {"y": "lifted and put back", "n": "missed", "d": "dropped after lift", "p": "pushed"}


def read(path):
    return list(csv.DictReader(open(path)))


class Frames:
    def __init__(self, folder):
        rows = read(folder / "frames.csv")
        self.folder, self.t, self.files = folder, [float(r["t"]) for r in rows], [r["file"] for r in rows]

    def at(self, t):
        i = max(0, bisect_right(self.t, t) - 1)
        return cv2.imread(str(self.folder / self.files[i]))


def label(img, lines, y0=18):
    for k, (text, color) in enumerate(lines):
        y = y0 + 18 * k
        cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rec")
    ap.add_argument("--episode", type=int, default=1)
    ap.add_argument("--pre-s", type=float, default=0.5)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=720, help="width of the side-by-side GIF")
    ap.add_argument("--title", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rec = Path(args.rec)
    ctl = [r for r in read(rec / "ctl.csv") if int(r["episode"]) == args.episode]
    res = {r["episode"]: r["result"].strip().lower() for r in read(rec / "results.csv")} \
        if (rec / "results.csv").exists() else {}
    start = next(i for i, r in enumerate(ctl) if r["phase"] != "wait")
    t0 = float(ctl[start]["mono"]) - args.pre_s
    rows = [r for r in ctl if float(r["mono"]) >= t0]
    front, wrist = Frames(rec / "front"), Frames(rec / "wrist")
    tmono = [float(r["mono"]) for r in rows]
    images = []
    for t in np.arange(t0, tmono[-1], 1.0 / args.fps):
        r = rows[max(0, bisect_right(tmono, t) - 1)]
        f, w = front.at(t), wrist.at(t)
        both = np.hstack([f, cv2.resize(w, (f.shape[1], f.shape[0]))])
        mode = {"0": "tracking", "1": "free"}.get(r.get("free", ""), "-")
        ph = r["phase"]
        color = (80, 220, 80) if ph == "policy" else (80, 200, 255)
        lines = [(args.title or f"policy D, episode {args.episode}", (255, 255, 255)),
                 (f"t {t - t0 - args.pre_s:5.2f} s  phase: {'D in control' if ph == 'policy' else ph + ' (scripted)'}", color),
                 (f"D mode: {mode}   gripper gap {float(r['gap_meas_mm']):.0f} mm", (255, 255, 255))]
        if ph in ("done", "abort") and res.get(str(args.episode)):
            lines.append((f"result: {RESULT.get(res[str(args.episode)], res[str(args.episode)])}", (80, 220, 255)))
        h = int(both.shape[0] * args.width / both.shape[1])
        small = cv2.resize(both, (args.width, h), interpolation=cv2.INTER_AREA)
        small = np.vstack([np.zeros((18 * 4 + 8, args.width, 3), np.uint8), small])  # text band on top
        label(small, lines)
        images.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).quantize(colors=128))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(out, save_all=True, append_images=images[1:], duration=int(1000 / args.fps), loop=0,
                   optimize=True)
    print(f"{out}: {len(images)} frames, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

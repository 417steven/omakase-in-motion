"""Make a report GIF of one grasp from a recorded rule_c_real session (front camera with tracker overlay).

Frames are matched to the control log by time: directly through the 'mono' column when the control
log has it (recordings from 2026-12-20 on); otherwise the runner clock (seconds since run.start)
is offset by one constant per session, found by re-running the tracker on the recorded frames and
matching its sushi track to the control log ('--align end' = old rule: last runner row = last frame,
only valid for single-episode sessions).

  $py make_gif.py 20261220_010107 --episode 1 --out renders/gif/v4_ep1.gif
  $py make_gif.py 20261219_232646 --out renders/gif/first_success.gif      # single-episode session
"""
from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"


def read(path):
    return list(csv.DictReader(open(path)))


def runner_log(stamp, backend):
    """the runner csv is written a second after the ctl csv, so its stamp can differ by one second"""
    for c in sorted(glob.glob(str(LOGS / f"rule_c_{backend}_{stamp[:-2]}*.csv"))):
        name = Path(c).name
        if not name.endswith(("_ctl.csv", "_results.csv")) and name >= f"rule_c_{backend}_{stamp}":
            return read(c)
    raise SystemExit(f"no runner log for {stamp}")


def session_clock(stamp, backend, fdir, frames, rl, starts):
    """constant C with frame_t = runner_t + C, by matching tracked sushi y (cached per session)"""
    import json
    import math
    import sys
    sys.path.insert(0, str(HERE))
    cache = fdir / "clock.json"
    if cache.exists():
        return json.loads(cache.read_text())["C"]
    import front_tracker as F
    from rule_c_real import Track, belt_to_arm
    to_arm = belt_to_arm(json.loads((HERE / "real_scene.json").read_text()))
    trk = F.make_tracker()
    x0, x1, y0, _ = trk.belt_xy
    trk.belt_xy = (x0, x1, y0, -0.03)          # incoming sushi only (put-back ones rest downstream)
    ft, fy = [], []
    for f in frames:
        t = float(f["t"])
        trk.update(cv2.imread(str(fdir / f["file"])), t)
        if trk.last_meas is not None:
            ft.append(t)
            fy.append(to_arm(Track(np.array(trk.last_meas, float), (0.0, 0.0), 0.0)).p[1])
    ft, fy = np.array(ft), np.array(fy)
    ctl = read(LOGS / f"rule_c_{backend}_{stamp}_ctl.csv")
    pts = []                                   # (runner t, tracked y) while the sushi is in clear view
    for r in ctl:
        ep = int(r.get("episode", 1) or 1)
        if r["phase"] in ("wait", "approach", "align") and r["sushi_y"] not in ("", "nan") and \
                not math.isnan(float(r["sushi_y"])) and float(r["sushi_y"]) < -0.07:
            pts.append((float(r["t"]) + starts[ep - 1], float(r["sushi_y"])))
    pts = np.array(pts)

    def cost(C):
        t = pts[:, 0] + C
        ok = (t > ft[0]) & (t < ft[-1])
        if ok.sum() < 30:
            return 1e9
        idx = np.clip(np.searchsorted(ft, t[ok]), 1, len(ft) - 1)
        near = np.minimum(np.abs(ft[idx] - t[ok]), np.abs(ft[idx - 1] - t[ok])) < 0.1
        if near.sum() < 30:
            return 1e9
        y = np.interp(t[ok], ft, fy)
        return float(np.median(np.abs(y[near] - pts[ok, 1][near]))) + 0.05 * (1 - near.mean())

    lo = float(frames[0]["t"]) - 5 - 0.0
    grid = np.arange(lo, lo + 60, 0.05)
    C = float(min(grid, key=cost))
    fine = np.arange(C - 0.1, C + 0.1, 0.005)
    C = float(min(fine, key=cost))
    print(f"session clock: frame_t = runner_t + {C:.3f} (median y mismatch {1000 * cost(C):.1f} mm)")
    cache.write_text(json.dumps({"C": C, "median_mm": 1000 * cost(C)}))
    return C


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stamp")
    ap.add_argument("--backend", default="real")
    ap.add_argument("--episode", type=int, default=1)
    ap.add_argument("--pre-s", type=float, default=0.5, help="start this long before 'approach'")
    ap.add_argument("--post-s", type=float, default=0.3, help="end this long after 'done' / abort")
    ap.add_argument("--width", type=int, default=400)
    ap.add_argument("--fps", type=float, default=15.0, help="recorded overlay frames are ~15 per second")
    ap.add_argument("--title", default="")
    ap.add_argument("--align", choices=("track", "end"), default="track")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    fdir = LOGS / f"rule_c_{args.backend}_{args.stamp}_frames"
    frames = read(fdir / "frames.csv")
    ctl = [r for r in read(LOGS / f"rule_c_{args.backend}_{args.stamp}_ctl.csv")
           if int(r.get("episode", 1) or 1) == args.episode]
    rl = runner_log(args.stamp, args.backend)
    starts, prev = [], None
    for r in rl:
        if r["phase"] == "wait" and prev != "wait":
            starts.append(float(r["t"]))
        prev = r["phase"]
    if ctl and ctl[0].get("mono"):
        offset = float(ctl[0]["mono"]) - float(ctl[0]["t"])
    elif args.align == "end":
        offset = starts[args.episode - 1] - float(rl[-1]["t"]) + float(frames[-1]["t"])
    else:
        offset = starts[args.episode - 1] + session_clock(args.stamp, args.backend, fdir, frames, rl, starts)

    phase_at = [(float(r["t"]), r["phase"]) for r in ctl]
    t_first = next(t for t, ph in phase_at if ph != "wait")
    t_last = phase_at[-1][0]
    t0, t1 = t_first - args.pre_s + offset, t_last + args.post_s + offset
    clip = [f for f in frames if t0 <= float(f["t"]) <= t1]
    if not clip:
        raise SystemExit("no frames in that window")
    images = []
    for f in clip:
        img = cv2.imread(str(fdir / f["file"]))
        tc = float(f["t"]) - offset
        ph = min(phase_at, key=lambda x: abs(x[0] - tc))[1]
        h = int(img.shape[0] * args.width / img.shape[1])
        img = cv2.resize(img, (args.width, h), interpolation=cv2.INTER_AREA)
        label = f"{args.title}  {ph}  t={tc:4.1f}s".strip()
        cv2.rectangle(img, (0, 0), (args.width, 22), (0, 0, 0), -1)
        cv2.putText(img, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        images.append(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).quantize(colors=128))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(out, save_all=True, append_images=images[1:], duration=int(1000 / args.fps), loop=0,
                   optimize=True)
    print(f"{out}: {len(images)} frames, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

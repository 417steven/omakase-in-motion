"""Step 7b: open-loop transfer test of policy D on a real recording (the arm does not move).

Replays a raw recording made with `rule_c_real.py --record-raw` (scripted baseline driving the arm):
at every control step the real front + wrist images and the real state are fed to D exactly as the
sim evaluation does (scripts/eval_policy_fragile.py), and D's 9-dim action is turned into a TCP
target. The question: on real images, does D aim at the sushi the way the baseline did?

State (30) = 7 measured joints (sim convention: deg, gripper 0..100) + 8 tracker features
(sushi - TCP, belt velocity, cos/sin 2*yaw, seen) + last 5 steps of gripper opening (servo),
pad compression (0: no pads sensing on the real arm) and sushi width (camera; 25 mm constant), mm.
Images: 640x480 BGR -> 320x240 RGB, /255.

  D:\\Pendulum-data\\RPL\\Scripts\\python.exe offline_policy.py D:\\Pendulum-data\\real_rec\\20261220_015901
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from bisect import bisect_right
from collections import deque
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OMAKASE = (HERE.parent if (HERE.parent / "omakase").is_dir() else HERE.parent / "omakase-in-motion")
sys.path.insert(0, str(OMAKASE))
sys.path.insert(0, str(OMAKASE / "scripts"))

TAU = 0.12                       # omakase.tracker.TAU: tracking base = sushi + v * TAU
SUSHI_MID_Z = 0.042 + 0.012      # real belt top + half the sushi height (arm frame)
DEFAULT_POLICY = r"D:\Pendulum-data\models\r3_082\diffusion_r3_082_D_s0"
PHASES = ("approach", "align", "descend", "close", "settle", "lift")


def read(path):
    return list(csv.DictReader(open(path)))


class Frames:
    """nearest earlier frame by monotonic time"""

    def __init__(self, folder):
        rows = read(folder / "frames.csv")
        self.folder, self.t, self.files = folder, [float(r["t"]) for r in rows], [r["file"] for r in rows]

    def at(self, t):
        i = max(0, bisect_right(self.t, t) - 1)
        img = cv2.imread(str(self.folder / self.files[i]))
        return cv2.cvtColor(cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB), \
            t - self.t[i]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rec")
    ap.add_argument("--policy", default=DEFAULT_POLICY)
    ap.add_argument("--episodes", type=int, nargs="+")
    ap.add_argument("--ddim-steps", type=int, default=10)
    ap.add_argument("--width-mm", type=float, default=25.0)
    ap.add_argument("--pre-s", type=float, default=1.0, help="start this long before 'approach'")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--images", choices=("real", "gray", "shuffle"), default="real",
                    help="ablation: gray = constant mid-gray images, shuffle = images from another episode")
    args = ap.parse_args()

    import torch
    from eval_policy import load_policy
    from gen_demos_fragile import TASK

    rec = Path(args.rec)
    ctl = read(rec / "ctl.csv")
    front, wrist = Frames(rec / "front"), Frames(rec / "wrist")
    policy, pre, post, cfg = load_policy(args.policy, args.device, None, 1, args.ddim_steps)
    eps = args.episodes or sorted({int(r["episode"]) for r in ctl})
    out_rows = []
    for ep in eps:
        rows = [r for r in ctl if int(r["episode"]) == ep]
        t_app = next((float(r["t"]) for r in rows if r["phase"] == "approach"), None)
        t_end = next((float(r["t"]) for r in rows if r["phase"] == "hold"), None)
        if t_app is None:
            continue
        rows = [r for r in rows if t_app - args.pre_s <= float(r["t"]) <= (t_end or 1e9)]
        policy.reset()
        h_open = deque([52.3] * 5, maxlen=5)
        h_pad = deque([0.0] * 5, maxlen=5)
        h_width = deque([args.width_mm] * 5, maxlen=5)
        tic = time.time()
        for r in rows:
            f = lambda k: float(r[k])
            q = np.array([f(f"q_meas_{j}") for j in range(7)], np.float32)
            tcp = np.array([f("tcp_x"), f("tcp_y"), f("tcp_z")])
            seen = r["sushi_x"] not in ("", "nan") and not math.isnan(f("sushi_x"))
            if seen:
                p = np.array([f("sushi_x"), f("sushi_y"), SUSHI_MID_Z])
                v = np.array([f("sushi_vx"), f("sushi_vy")])
                yaw = math.radians(f("sushi_yaw_deg"))
                feats = np.array([*(p - tcp), *v, math.cos(2 * yaw), math.sin(2 * yaw), 1.0], np.float32)
            else:
                feats = np.zeros(8, np.float32)
            h_open.appendleft(f("gap_meas_mm"))
            h_pad.appendleft(0.0)
            h_width.appendleft(args.width_mm)
            st = np.concatenate([q, feats, np.array([*h_open, *h_pad, *h_width], np.float32)])
            t_img = f("mono")
            if args.images == "shuffle":                    # same moment of a different episode
                other = [x for x in ctl if int(x["episode"]) == (ep % max(eps)) + 1]
                t_img = float(min(other, key=lambda x: abs(float(x["t"]) - f("t")))["mono"])
            img_f, lag_f = front.at(t_img)
            img_w, lag_w = wrist.at(t_img)
            if args.images == "gray":
                img_f = np.full_like(img_f, 128)
                img_w = np.full_like(img_w, 128)
            batch = {"observation.state": torch.from_numpy(st).float()[None].to(args.device), "task": [TASK]}
            for cam, img in (("front", img_f), ("wrist", img_w)):
                batch[f"observation.images.{cam}"] = \
                    (torch.from_numpy(img).permute(2, 0, 1).float() / 255.0)[None].to(args.device)
            with torch.inference_mode():
                a = post(policy.select_action(pre(batch))).squeeze(0).float().cpu().numpy()
            base = p + np.array([*v * TAU, 0.0]) if seen else None
            target = base + a[0:3] if (a[8] < 0.5 and base is not None) else a[3:6]
            out_rows.append({
                "episode": ep, "t": f("t"), "phase": r["phase"], "free_flag": round(float(a[8]), 3),
                "d_target_x": target[0], "d_target_y": target[1], "d_target_z": target[2],
                "d_rel_x": a[0], "d_rel_y": a[1], "d_rel_z": a[2],
                "d_yaw_deg": math.degrees(a[6]), "d_grip": a[7],
                "base_hand_x": f("hand_x"), "base_hand_y": f("hand_y"), "base_hand_z": f("hand_z"),
                "base_yaw_deg": f("hand_yaw_deg"), "base_grip": f("q_cmd_6"),
                "sushi_x": f("sushi_x") if seen else "", "sushi_y": f("sushi_y") if seen else "",
                "sushi_yaw_deg": f("sushi_yaw_deg"), "tcp_x": tcp[0], "tcp_y": tcp[1], "tcp_z": tcp[2],
                "img_lag_front_ms": round(1000 * lag_f, 1), "img_lag_wrist_ms": round(1000 * lag_w, 1)})
        print(f"episode {ep}: {len(rows)} steps in {time.time() - tic:.0f} s", flush=True)
    out = rec / f"offline_D_ddim{args.ddim_steps}{'' if args.images == 'real' else '_' + args.images}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print("wrote", out)
    summarize(out_rows)


def summarize(rows):
    """where D aims, compared with the sushi and with the baseline's hand, per phase"""
    print(f"\n{'phase':9s} {'n':>4s} {'free%':>6s} {'D-sushi xy mm (med |.|)':>24s} {'D-base xyz mm (median)':>28s} "
          f"{'D yaw - base yaw':>17s} {'D grip / base grip':>19s}")
    for ph in PHASES:
        R = [r for r in rows if r["phase"] == ph and r["sushi_x"] != ""]
        if not R:
            continue
        dt = np.array([[r["d_target_x"], r["d_target_y"], r["d_target_z"]] for r in R], float)
        su = np.array([[r["sushi_x"], r["sushi_y"]] for r in R], float)
        bh = np.array([[r["base_hand_x"], r["base_hand_y"], r["base_hand_z"]] for r in R], float)
        dy = np.array([math.degrees(math.remainder(math.radians(r["d_yaw_deg"] - r["base_yaw_deg"]), math.pi))
                       for r in R])
        free = np.mean([r["free_flag"] >= 0.5 for r in R]) * 100
        e_su = np.median(np.linalg.norm(dt[:, :2] - su, axis=1)) * 1000
        e_b = np.median(dt - bh, axis=0) * 1000
        g = np.median([r["d_grip"] for r in R]), np.median([r["base_grip"] for r in R])
        print(f"{ph:9s} {len(R):4d} {free:6.0f} {e_su:24.1f} {np.array2string(np.round(e_b, 1)):>28s} "
              f"{np.median(np.abs(dy)):17.1f} {g[0]:9.1f} / {g[1]:7.1f}")


if __name__ == "__main__":
    main()

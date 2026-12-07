"""Evaluate the scripted groups of the plan (W5 / W6) on the fragile sushi.

  A        no pad,  fixed opening w at v      (w sweep 22..18 mm + the hard-sushi expert's opening)
  B        pad,     fixed opening w at v      (same sweep)
  C        pad,     stop when pad force >= F  (F sweep 0.3, 0.5, 1, 2 N  x  v sweep 1, 3, 10 mm/s)
  teacher  pad,     privileged stop at 0.6 x break compression (upper bound for D / F)

Every group sees the SAME test episodes: episode i of condition (t, belt speed) uses seed
base + i for the sushi and the episode, whatever the group or setting (plan W6).

  python scripts/eval_fragile.py --group A B C teacher --n 50 --workers 12 --out results_fragile
  python scripts/eval_fragile.py --group C --n 10 --t 0.1 0.9          # quick look

Sensitivity analysis (plan: 硬度和散掉門檻各放大、縮小一倍; added 2026-12-05):
  --k-scale 2        sushi stiffness x2 (after sampling, so episode i keeps the same sushi otherwise)
  --break-scale 0.5  break compression x0.5
  --k-pad 1.0        pad stiffness nominal, N/mm (default 0.75). The controller's force estimate is
                     calibrated to the same value, as it would be after measuring the real pad.

Writes <out>/episodes.csv (one row per episode, plan W6 columns + extras) and <out>/summary.json.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import multiprocessing as mp
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from omakase.env import EpisodeCfg
from omakase.fragile import BELT_SPEEDS, FAIL_LABELS, T_GRID, FragileParams, FragileSushiEnv, PadSensor
from omakase.grasp import FixedOpening, ForceRule, GraspController, Teacher

W_SWEEP_MM = (22, 21, 20, 19, 18)
W_HARD_REL_MM = -5.25          # hard-sushi expert: contact width - 2 x mean squeeze (2.625 mm / finger)
F_SWEEP = (0.3, 0.5, 1.0, 2.0)
V_SWEEP_MM = (1, 3, 10)


def settings(group, Fs=F_SWEEP, Vs=V_SWEEP_MM):
    """(pad, setting label, strategy factory) for one group"""
    if group in ("A", "B"):
        pad = "rigid" if group == "A" else "spring"
        out = [(pad, f"w={w}mm", (lambda w=w: FixedOpening(w / 1000, 0.003))) for w in W_SWEEP_MM]
        out.append((pad, f"w=hard({W_HARD_REL_MM:+g}mm)", lambda: FixedOpening(W_HARD_REL_MM / 1000, 0.003, rel=True)))
        return out
    if group == "C":
        return [("spring", f"F={F}N,v={v}mm/s", (lambda F=F, v=v: ForceRule(F, v / 1000)))
                for F, v in itertools.product(Fs, Vs)]
    if group == "teacher":
        return [("spring", "teacher", lambda: Teacher())]
    raise ValueError(group)


_ENVS = {}


def _env(pad):
    if pad not in _ENVS:
        _ENVS[pad] = FragileSushiEnv(pad=pad)
    return _ENVS[pad]


def episode_cfg(seed, speed):
    rng = np.random.default_rng(seed)
    yaw = float(rng.choice([0.0, math.pi / 4, math.pi / 2]) + rng.normal(0, 0.08))
    return EpisodeCfg(speed=speed, sushi="shari", yaw=yaw, start_dist=0.30 + float(rng.uniform(-0.02, 0.02)),
                      seed=seed, max_steps=20 * 30)


def run_one(job):
    group, idx, t, speed, seed, Fs, Vs, vel_err, sens = job
    k_scale, break_scale, k_pad = sens
    pad, label, make = settings(group, Fs, Vs)[idx]
    strat = make()
    env = _env(pad)
    ctl = GraspController(env, strat, pad=PadSensor(k_nominal=k_pad))
    if not hasattr(env, "_home_done"):
        env.home_q = ctl.home_q(); env._home_done = True
    cfg = episode_cfg(seed, speed)
    fp = FragileParams.sample(np.random.default_rng(seed + 11), t=t, vel_err=vel_err, k_pad_nominal=k_pad)
    fp.k_whole *= k_scale
    fp.break_ratio *= break_scale
    env.reset(cfg, fp)
    ctl.reset(np.random.default_rng(seed + 23))
    for _ in range(cfg.max_steps):
        env.step(ctl.act())
        if ctl.finished:
            break
    r = env.evaluate()
    row = dict(group=group, setting=label, pad=pad, seed=seed, t=t, belt_speed=speed)
    row.update(vel_err_range=vel_err, width_mm=round(1000 * fp.width, 3), offset_mm=round(1000 * fp.offset, 3), mu=round(fp.mu, 3),
               k_whole=round(fp.k_whole, 1), break_ratio=round(fp.break_ratio, 4), vel_err=round(fp.vel_err, 4),
               k_scale=k_scale, break_scale=break_scale, k_pad_nominal=k_pad)
    row.update(r)
    row.update(ctl.summary())
    row["sim_time_s"] = round(env.data.time, 2)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", nargs="+", default=["A", "B", "C", "teacher"])
    ap.add_argument("--n", type=int, default=50, help="episodes per condition (plan: >= 50)")
    ap.add_argument("--t", type=float, nargs="+", default=list(T_GRID))
    ap.add_argument("--speed", type=float, nargs="+", default=None,
                    help="belt speeds m/s (default 0.10 for A/B/C, all three for the teacher)")
    ap.add_argument("--seed", type=int, default=50_000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--F", type=float, nargs="+", default=list(F_SWEEP), help="group C force thresholds, N")
    ap.add_argument("--v", type=float, nargs="+", default=list(V_SWEEP_MM), help="group C closing speeds, mm/s")
    ap.add_argument("--vel-err", type=float, default=0.05,
                    help="tracker speed error while the gripper hides the sushi, +- fraction (plan 2.2 assumes 5%%)")
    ap.add_argument("--k-scale", type=float, default=1.0, help="sensitivity: sushi stiffness x this")
    ap.add_argument("--break-scale", type=float, default=1.0, help="sensitivity: break compression x this")
    ap.add_argument("--k-pad", type=float, default=0.75, help="pad stiffness nominal, N/mm (controller calibrated to it)")
    ap.add_argument("--only", nargs="+", default=None, help="run only these setting labels, e.g. w=19mm teacher")
    ap.add_argument("--out", default="results_fragile")
    args = ap.parse_args()

    jobs = []
    for g in args.group:
        speeds = args.speed or ([0.10] if g in ("A", "B", "C") else list(BELT_SPEEDS))
        Fs, Vs = tuple(args.F), tuple(int(v) if float(v).is_integer() else v for v in args.v)
        for si, st in enumerate(settings(g, Fs, Vs)):
            if args.only and st[1] not in args.only:
                continue
            for t in args.t:
                for v in speeds:
                    for i in range(args.n):
                        jobs.append((g, si, t, v, args.seed + i, Fs, Vs, args.vel_err,
                                     (args.k_scale, args.break_scale, 1000.0 * args.k_pad)))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} episodes on {args.workers} workers -> {out}", flush=True)
    t0 = time.time()
    rows = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for k, row in enumerate(pool.imap_unordered(run_one, jobs, chunksize=4)):
            rows.append(row)
            if (k + 1) % 200 == 0 or k + 1 == len(jobs):
                print(f"  {k+1}/{len(jobs)}  {time.time()-t0:.0f}s", flush=True)
    rows.sort(key=lambda r: (r["group"], r["setting"], r["t"], r["belt_speed"], r["seed"]))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)

    summ = defaultdict(lambda: defaultdict(dict))
    by = defaultdict(list)
    for r in rows:
        by[(r["group"], r["setting"], r["belt_speed"], r["t"])].append(r)
    for (g, s, v, t), rs in sorted(by.items()):
        c = Counter(r["fail"] or "success" for r in rs)
        summ[g][f"{s} @ {v} m/s"][f"t={t}"] = dict(
            n=len(rs), success=round(np.mean([r["success"] for r in rs]), 3),
            fails={FAIL_LABELS[k or None] if k != "success" else "成功": n for k, n in c.items()},
            max_comp_mm=round(float(np.mean([r["max_comp_mm"] for r in rs])), 3))
    for g in summ:
        for s in summ[g]:
            allr = [r for r in rows if r["group"] == g and f"{r['setting']} @ {r['belt_speed']} m/s" == s]
            summ[g][s]["all_t"] = round(float(np.mean([r["success"] for r in allr])), 3)
    (out / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    for g in summ:
        print(f"== {g}")
        for s, d in summ[g].items():
            per_t = "  ".join(f"{k[2:]}:{v['success']:.2f}" for k, v in d.items() if k.startswith("t="))
            print(f"  {s:34s} all {d['all_t']:.2f} | {per_t}")
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

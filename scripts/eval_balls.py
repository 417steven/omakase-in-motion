"""Evaluate the scripted groups on the ball sushi (omakase/balls.py), one kind of sushi: the one
measured in the team's press test, with +-10 % material variation per episode.

  A        no pad,  fixed opening w at 3 mm/s   (w sweep 24..20 mm + the hard-sushi expert's opening)
  B        pad,     fixed opening w             (same sweep)
  C        pad,     stop when pad force >= F    (F 0.3, 0.5, 1, 2 N  x  v 1, 3, 10 mm/s)
  teacher  pad,     privileged stop at 0.6 x crush_set of true compression
  oracle   pad,     privileged: stop on the TRUE pad force F, perfect tracking, no aim error
                    (the upper bound D / E / F learn from; F x v from ORACLE_F x ORACLE_V)

Every group sees the same episodes (seed base + i) at each belt speed (0.05, 0.10, 0.15 m/s).

  python scripts/eval_balls.py --mat results_balls/press_fit.json --n 50 --workers 90 --out results_balls/eval

Writes <out>/episodes.csv, <out>/summary.json, and <out>/rescore.csv: success rate of every
setting under other 夾散 rules (permanent set 1-5 mm, with / without "in pieces"), so the rule
can be changed without re-running.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import time
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

import eval_fragile as ev
from balls_rescore import reclassify  # noqa: F401  (MuJoCo-free, shared with the plots)
from omakase.balls import SET_LEVELS_MM, BallMaterial, BallSushiEnv
from omakase.fragile import BELT_SPEEDS, FAIL_LABELS, FragileParams, PadSensor
from omakase.grasp import FixedOpening, ForceRule, GraspController, Oracle, Teacher

W_SWEEP_MM = (24, 23, 22, 21, 20)      # the measured sushi is 25 mm wide
ORACLE_F = (0.3, 0.5, 0.8, 1.2)        # N
ORACLE_V = (5, 10)                     # mm/s


def settings(group, Fs=ev.F_SWEEP, Vs=ev.V_SWEEP_MM, Ws=W_SWEEP_MM):
    if group in ("A", "B"):
        pad = "rigid" if group == "A" else "spring"
        out = [(pad, f"w={w}mm", (lambda w=w: FixedOpening(w / 1000, 0.003))) for w in Ws]
        out.append((pad, f"w=hard({ev.W_HARD_REL_MM:+g}mm)", lambda: FixedOpening(ev.W_HARD_REL_MM / 1000, 0.003, rel=True)))
        return out
    if group == "C":
        return [("spring", f"F={F}N,v={v}mm/s", (lambda F=F, v=v: ForceRule(F, v / 1000))) for F in Fs for v in Vs]
    if group == "teacher":
        return [("spring", "teacher", lambda: Teacher())]
    if group == "oracle":
        return [("spring", f"oracle F={F}N,v={v}mm/s", (lambda F=F, v=v: Oracle(F, v / 1000)))
                for F in ORACLE_F for v in ORACLE_V]
    raise ValueError(group)


_ENVS = {}


def load_mat(mat_json):
    """BallMaterial from press_fit.json (its "material" entry) or a flat json; None -> default"""
    mat = BallMaterial()
    if mat_json:
        j = json.loads(Path(mat_json).read_text(encoding="utf-8"))
        mat = replace(mat, **{k: v for k, v in j.get("material", j).items() if k in asdict(mat)})
    return mat


def world_kw(mat_json):
    """BallSushiEnv settings a press-fit json was fitted with: its nigiri lattice ("lattice") and
    contact stiffness ("contact_tc"). {} for older jsons (the box lattice and soft contact as before).
    The timestep is not taken from here: pass the json's "timestep" on the command line."""
    if not mat_json:
        return {}
    j = json.loads(Path(mat_json).read_text(encoding="utf-8"))
    kw = {}
    ng = (j.get("lattice") or {}).get("nigiri")
    if ng:
        kw["grade"] = ("nigiri", *ng[:4], int(ng[4]), *ng[5:])
    if j.get("contact_tc") is not None:
        kw["contact_tc"] = float(j["contact_tc"])
    return kw


def _env(pad, mat_json, n, timestep, crush_set):
    key = (pad, mat_json, tuple(n), timestep, crush_set)
    if key not in _ENVS:
        _ENVS[key] = BallSushiEnv(pad=pad, mat=load_mat(mat_json), n=tuple(n), timestep=timestep, crush_set=crush_set,
                                  **world_kw(mat_json))
    return _ENVS[key]


def run_one(job):
    group, idx, speed, seed, Fs, Vs, mat_json, n, timestep, crush_set, Ws = job
    pad, label, make = settings(group, Fs, Vs, Ws)[idx]
    env = _env(pad, mat_json, n, timestep, crush_set)
    ctl = GraspController(env, make(), pad=PadSensor())
    if not hasattr(env, "_home_done"):
        env.home_q = ctl.home_q(); env._home_done = True
    cfg = ev.episode_cfg(seed, speed)
    fp = FragileParams.sample(np.random.default_rng(seed + 11), t=0.5)
    t0 = time.time()
    env.reset(cfg, fp)
    ctl.reset(np.random.default_rng(seed + 23))
    for _ in range(cfg.max_steps):
        env.step(ctl.act())
        if ctl.finished:
            break
    r = env.evaluate()
    row = dict(group=group, setting=label, pad=pad, seed=seed, belt_speed=speed,
               offset_mm=round(1000 * fp.offset, 3), mu=round(fp.mu, 3), vel_err=round(fp.vel_err, 4),
               mass_g=round(1000 * env.fp.mass, 2),
               **{f"mat_{k}": round(v, 2) for k, v in asdict(env.mat).items() if k in ("E", "sy1", "st")})
    row.update(r)
    row.update(ctl.summary())
    row["sim_time_s"] = round(env.data.time, 2)
    row["wall_s"] = round(time.time() - t0, 1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", nargs="+", default=["A", "B", "C", "teacher"])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--speed", type=float, nargs="+", default=list(BELT_SPEEDS))
    ap.add_argument("--seed", type=int, default=50_000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--F", type=float, nargs="+", default=list(ev.F_SWEEP))
    ap.add_argument("--v", type=float, nargs="+", default=list(ev.V_SWEEP_MM))
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--w", type=float, nargs="+", default=list(W_SWEEP_MM), help="group A / B fixed openings, mm")
    ap.add_argument("--mat", default="results_balls/press_fit.json")
    ap.add_argument("--balls", type=int, nargs=3, default=[6, 3, 3])
    ap.add_argument("--timestep", type=float, default=1 / 4800)
    ap.add_argument("--crush-set", type=float, default=3.0,
                    help="mm, 夾散 rule (set > this or in pieces); 2.5 until 2026-12-08")
    ap.add_argument("--out", default="results_balls/eval")
    args = ap.parse_args()
    mat_json = args.mat if args.mat and Path(args.mat).exists() else None
    if args.mat and not mat_json:
        print(f"WARNING: {args.mat} not found, using the default BallMaterial")
    Fs, Vs = tuple(args.F), tuple(int(v) if float(v).is_integer() else v for v in args.v)
    Ws = tuple(int(w) if float(w).is_integer() else w for w in args.w)
    jobs = []
    for g in args.group:
        for si, st in enumerate(settings(g, Fs, Vs, Ws)):
            if args.only and st[1] not in args.only:
                continue
            for v in args.speed:
                for i in range(args.n):
                    jobs.append((g, si, v, args.seed + i, Fs, Vs, mat_json, tuple(args.balls), args.timestep,
                                 args.crush_set / 1000, Ws))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} episodes on {args.workers} workers -> {out}", flush=True)
    t0 = time.time()
    rows = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for k, row in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1)):
            rows.append(row)
            if (k + 1) % 100 == 0 or k + 1 == len(jobs):
                print(f"  {k+1}/{len(jobs)}  {time.time()-t0:.0f}s", flush=True)
    rows.sort(key=lambda r: (r["group"], r["setting"], r["belt_speed"], r["seed"]))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)

    by = defaultdict(list)
    for r in rows:
        by[(r["group"], r["setting"], r["belt_speed"])].append(r)
    summ = defaultdict(dict)
    for (g, s, v), rs in sorted(by.items()):
        c = Counter(r["fail"] or "success" for r in rs)
        summ[g][f"{s} @ {v} m/s"] = dict(
            n=len(rs), success=round(float(np.mean([r["success"] for r in rs])), 3),
            fails={FAIL_LABELS[k or None] if k != "success" else "成功": n for k, n in c.items()},
            max_comp_mm=round(float(np.mean([r["max_comp_mm"] for r in rs])), 3),
            perm_set_mm=round(float(np.mean([r["perm_set_mm"] for r in rs])), 3),
            in_pieces=round(float(np.mean([r["pieces"] >= 2 for r in rs])), 3),
            peak_force_N=round(float(np.mean([r["peak_force_N"] for r in rs])), 3))
    (out / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")

    with open(out / "rescore.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "setting", "belt_speed", "set_mm", "pieces_count_as_crushed", "success"])
        for (g, s, v), rs in sorted(by.items()):
            for lv in SET_LEVELS_MM:
                for pc in (True, False):
                    w.writerow([g, s, v, lv, pc, round(float(np.mean([reclassify(r, lv, pc) == "" for r in rs])), 3)])
    for g in summ:
        print(f"== {g}")
        for s, d in summ[g].items():
            print(f"  {s:34s} {d['success']:.2f}  set {d['perm_set_mm']:.2f} mm  pieces {d['in_pieces']:.2f}  {d['fails']}")
    print(f"done in {time.time()-t0:.0f}s; mean wall per episode "
          f"{np.mean([r['wall_s'] for r in rows]):.1f}s")


if __name__ == "__main__":
    main()

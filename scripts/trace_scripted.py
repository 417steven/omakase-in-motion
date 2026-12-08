"""Per-step trace of the demonstrator (group C's force rule) on the ball sushi, with the same columns as
eval_policy_fragile.py --trace, so a learned policy can be compared step by step on the same seeds.

  PYTHONPATH=$PWD:$PWD/scripts python scripts/trace_scripted.py --seeds 50000 50001 50002 --speed 0.1 \
      --out results_balls_DF_diag/C_trace
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import eval_balls as eb
import eval_fragile as ev
from omakase.fragile import FragileParams
from omakase.grasp import GraspController, PadSensor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[50000, 50001, 50002])
    ap.add_argument("--speed", type=float, default=0.10)
    ap.add_argument("--mat", default="results_balls/press_fit.json")
    ap.add_argument("--timestep", type=float, default=1 / 4800, help="1/4800 = the physics D/F were trained/evaluated in")
    ap.add_argument("--setting", default="F=0.5N,v=10mm/s")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    env = eb._env("spring", a.mat, (6, 3, 3), a.timestep, 3.0 / 1000)
    make = next(s for s in eb.settings("C", (0.5,), (10,)) if s[1] == a.setting)[2]
    for seed in a.seeds:
        pad = PadSensor()
        ctl = GraspController(env, make(), pad=pad)
        if not hasattr(env, "_home_done"):
            env.home_q = ctl.home_q(); env._home_done = True
        cfg = ev.episode_cfg(seed, a.speed)
        fp = FragileParams.sample(np.random.default_rng(seed + 11), t=0.5)
        env.reset(cfg, fp)
        ctl.reset(np.random.default_rng(seed + 23))
        trace = []
        for k in range(cfg.max_steps):
            act = ctl.act()
            env.step(act)
            pf = env.pad_forces()
            mid = 0.5 * (env.data.geom_xpos[env.g_pl] + env.data.geom_xpos[env.g_pr])
            rel = env.sushi_center() - mid
            trace.append(dict(k=k, t=round(env.data.time, 4), raw=round(float(act[6]), 3), cmd=round(float(act[6]), 3),
                              free="", guard=ctl.phase, opening_mm=round(1000 * env.opening(), 3),
                              f_l=round(float(pf[0]), 4), f_r=round(float(pf[1]), 4),
                              f_est=round(float(pad.force_est), 4), lift_mm=round(1000 * env.max_lift, 2),
                              rel_x_mm=round(1000 * rel[0], 2), rel_y_mm=round(1000 * rel[1], 2),
                              rel_z_mm=round(1000 * rel[2], 2)))
            if ctl.finished:
                break
        r = env.evaluate()
        with open(out / f"trace_{seed}_v{a.speed}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(trace[0])); w.writeheader(); w.writerows(trace)
        print(f"seed {seed}: {r['fail'] or 'OK'}  max_comp {r['max_comp_mm']:.2f} mm  steps {len(trace)}", flush=True)


if __name__ == "__main__":
    main()

"""Check that the command layer does not change rule C's behaviour in sim.

Runs the same fragile-sushi episodes twice: rule C straight into the sim, and rule C through
CommandLayer + SimCello (sim -> real degrees -> clamps/slew/guard -> back to sim).

  $py verify_layer.py --n 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str((HERE.parent if (HERE.parent / "omakase").is_dir() else HERE.parent / "omakase-in-motion")))
sys.path.insert(0, str((HERE.parent if (HERE.parent / "omakase").is_dir() else HERE.parent / "omakase-in-motion") / "scripts"))
import mapping  # noqa: E402
from cello_io import Monitor, SimCello  # noqa: E402
from command_layer import CommandLayer, Limits, WorkspaceGuard  # noqa: E402
from runner import Runner, Stop  # noqa: E402
from omakase.fragile import FragileParams, FragileSushiEnv, PadSensor  # noqa: E402
from omakase.grasp import ForceRule, GraspController  # noqa: E402
from eval_fragile import episode_cfg  # noqa: E402


def episode(env, seed, t, via_layer, cal, m, F, v):
    ctl = GraspController(env, ForceRule(F, v), pad=PadSensor(k_nominal=750.0))
    if not getattr(env, "_home_done", False):
        env.home_q = ctl.home_q(); env._home_done = True
    cfg = episode_cfg(seed, 0.10)
    fp = FragileParams.sample(np.random.default_rng(seed + 11), t=t, vel_err=0.05, k_pad_nominal=750.0)
    env.reset(cfg, fp)
    ctl.reset(np.random.default_rng(seed + 23))
    info = ""
    if not via_layer:
        for _ in range(cfg.max_steps):
            env.step(ctl.act())
            if ctl.finished:
                break
    else:
        backend = SimCello(env, m)
        limits = Limits.build(cal, m).including(backend.read()[0])
        layer = CommandLayer(m, limits, WorkspaceGuard())
        run = Runner(backend, layer, Monitor(limits.bounds), realtime=False)
        run.start()
        steps = iter(range(cfg.max_steps))
        try:
            run.run(lambda obs, tt: None if ctl.finished or next(steps, None) is None else ctl.act(),
                    max_s=cfg.max_steps / 30 + 1)
        except Stop as e:
            info = f"STOP {e}"
        info = info or f"slewed {run.n_slewed} clamped {run.n_clamped} track {[round(x, 1) for x in run.max_track_err]}"
    r = env.evaluate()
    return r["success"], r["fail"], info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--t", type=float, default=0.5, help="sushi fragility parameter")
    ap.add_argument("--F", type=float, default=0.5)
    ap.add_argument("--v", type=float, default=0.010)
    ap.add_argument("--seed", type=int, default=50_000)
    args = ap.parse_args()
    from bounded_base_follow import FOLLOWER_CAL, calibration
    cal, m = calibration(FOLLOWER_CAL), mapping.load()
    env = FragileSushiEnv(pad="spring")
    ok = {False: 0, True: 0}
    for i in range(args.n):
        s = args.seed + i
        res = {via: episode(env, s, args.t, via, cal, m, args.F, args.v) for via in (False, True)}
        for via in res:
            ok[via] += res[via][0]
        print(f"seed {s}: direct {res[False][0]!s:5} {res[False][1]:10} | layer {res[True][0]!s:5} "
              f"{res[True][1]:10} {res[True][2]}", flush=True)
    print(f"success: direct {ok[False]}/{args.n}, through layer {ok[True]}/{args.n}")


if __name__ == "__main__":
    main()

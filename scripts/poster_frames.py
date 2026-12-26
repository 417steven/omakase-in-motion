"""High-resolution stills of one ball-sushi episode (same episode and controller as eval_balls.py), for print.

  python scripts/poster_frames.py --group C --F 1.0 --v 10 --seed 50000 --out results_balls/poster_frames/C_1N_v10_s50000
Writes <camera>_<step>.jpg (1280 x 960) every --every control steps plus steps.json (time, lift, phase, result).
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

import eval_balls as eb
import eval_fragile as ev
from omakase.balls import BallSushiEnv
from omakase.fragile import FragileParams, PadSensor
from omakase.grasp import GraspController

ap = argparse.ArgumentParser()
ap.add_argument("--group", required=True)
ap.add_argument("--F", type=float, default=1.0); ap.add_argument("--v", type=float, default=10); ap.add_argument("--w", type=float, default=18)
ap.add_argument("--seed", type=int, required=True); ap.add_argument("--speed", type=float, default=0.10)
ap.add_argument("--mat", default="results_balls/fit_joint29/press_fit.json")
ap.add_argument("--timestep", type=float, default=3.223454519070822e-05)
ap.add_argument("--every", type=int, default=3); ap.add_argument("--smoke", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
n = lambda x: int(x) if float(x).is_integer() else x
want = f"w={n(a.w)}mm" if a.group in "AB" else f"F={a.F}N,v={n(a.v)}mm/s"
pad, label, make = next(s for s in eb.settings(a.group, (a.F,), (n(a.v),), (n(a.w),)) if s[1] == want)
env = BallSushiEnv(pad=pad, mat=eb.load_mat(a.mat), timestep=a.timestep, crush_set=1.0, render=True, **eb.world_kw(a.mat))
ctl = GraspController(env, make(), pad=PadSensor())
env.home_q = ctl.home_q()
cfg = ev.episode_cfg(a.seed, a.speed)
env.reset(cfg, FragileParams.sample(np.random.default_rng(a.seed + 11), t=0.5))
ctl.reset(np.random.default_rng(a.seed + 23))
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
R = mujoco.Renderer(env.model, 960, 1280)
close = mujoco.MjvCamera(); close.distance, close.azimuth, close.elevation = 0.42, 60, -28
log = []
for k in range(a.smoke or cfg.max_steps):
    env.step(ctl.act())
    if k % a.every == 0 or ctl.finished:
        close.lookat[:] = env.sushi_center()
        for name, cam in (("overview", "overview"), ("front", "front"), ("wrist", "wrist"), ("close", close)):
            R.update_scene(env.data, cam)
            Image.fromarray(R.render()).save(out / f"{name}_{k:04d}.jpg", quality=95)
        log.append(dict(k=k, t=float(env.data.time), lift_mm=1000 * float(env.max_lift), phase=str(ctl.phase)))
    if ctl.finished:
        break
r = env.evaluate()
json.dump(dict(setting=label, seed=a.seed, speed=a.speed, result={x: str(y) for x, y in r.items()}, steps=log),
          open(out / "steps.json", "w"), indent=0)
print(a.out, label, "placed", r.get("placed"), "fail", r.get("fail"), "set", r.get("perm_set_mm"))

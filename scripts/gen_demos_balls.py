"""Demonstrations on the ball sushi for the learned groups D and F (as gen_demos_fragile.py), with
both datasets written from the SAME rollouts (they differ only in the action label) and the
rollouts run in parallel worker processes.

  D  action = 9-dim decomposed label (rel xyz to the tracked sushi | abs xyz | yaw | gripper | free)
  F  action = 7 joint commands (deg) + gripper
  observation = FragileObs state + front / wrist images (same as the split-sushi D / F)

Demonstrator: --teacher force  -> group C's force rule (ForceRule F, v: pad sensor, no privileged info)
              --teacher teacher -> the privileged Teacher (true compression)
              --teacher oracle  -> the privileged Oracle (true pad force F, perfect tracking, no aim
                                   error). The controller uses its perfect tracker, but the saved
                                   observation and the D label use a separate noisy tracker, i.e.
                                   what the student will see at test time.
Only successful demos are kept. Training seeds are seed*1e6 + i; the test episodes use 50000+.

  python scripts/gen_demos_balls.py --mat results_balls/press_fit.json --teacher force --F 0.5 --v 0.010 \
      --n 200 --workers 10 --out-D data/balls_D --out-F data/balls_F
  python scripts/gen_demos_balls.py --n 2 --workers 2 --dry-run
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import shutil
import time
from collections import deque
from pathlib import Path

import numpy as np

from omakase.balls import BallSushiEnv
from omakase.env import FPS, EpisodeCfg
from omakase.fragile import BELT_SPEEDS, FragileObs, FragileParams, NoisyTracker, PadSensor
from omakase.grasp import ForceRule, GraspController, Oracle, Teacher
from omakase.scene import SceneCfg
from omakase.tracker import encode_action

from eval_balls import load_mat, world_kw                                         # noqa: E402  (same folder)
from gen_demos_fragile import FREE_PHASES, TASK, features, state_names  # noqa: E402

_G = {}


def _init(mat_json, teacher, F, v, timestep=1 / 4800, crush_set=None, arm_lag=0.0):
    kw = {} if crush_set is None else dict(crush_set=crush_set)
    env = BallSushiEnv(pad="spring", mat=load_mat(mat_json), render=True, cameras=("front", "wrist"),
                       timestep=timestep, **kw, **world_kw(mat_json))
    strat = {"teacher": lambda: Teacher(v=v), "oracle": lambda: Oracle(F, v)}.get(teacher, lambda: ForceRule(F, v))()
    # arm lag (2026-12-21, sim-to-real): commands reach the motors arm_lag s late; the teacher aims that
    # much further ahead (its velocity feed-forward is 0.04 s without lag)
    ctl = GraspController(env, strat, pad=PadSensor(), tau_ff=0.04 + arm_lag)
    env.home_q = ctl.home_q()
    # the student's tracker (noisy, occluded): same as at test time; only differs from ctl.tracker
    # for a privileged demonstrator
    student = NoisyTracker(env) if ctl.privileged else None
    _G.update(env=env, ctl=ctl, obsb=FragileObs(env), student=student, lag_steps=int(round(arm_lag * FPS)))


def episode(seed, speeds, vel_err):
    """as eval_fragile.episode_cfg, belt speed drawn from `speeds` (per seed, so order-free)"""
    r = np.random.default_rng(seed)
    yaw = float(r.choice([0.0, math.pi / 4, math.pi / 2]) + r.normal(0, 0.08))
    speed = float(np.random.default_rng(seed + 7).choice(speeds))
    cfg = EpisodeCfg(speed=speed, sushi="shari", yaw=yaw, start_dist=0.30 + float(r.uniform(-0.02, 0.02)),
                     seed=seed, max_steps=20 * FPS)
    fp = FragileParams.sample(np.random.default_rng(seed + 11), t=0.5, vel_err=vel_err)
    return cfg, fp


def _roll(job):
    seed, speeds, vel_err = job
    env, ctl, obsb, student = _G["env"], _G["ctl"], _G["obsb"], _G["student"]
    cfg, fp = episode(seed, speeds, vel_err)
    obs = env.reset(cfg, fp)
    env.act_delay = _G["lag_steps"]
    ctl.reset(np.random.default_rng(seed + 23))
    obsb.reset(np.random.default_rng(seed + 31))
    if student is not None:
        student.reset(np.random.default_rng(seed + 41))
    frames, tail = [], 0
    for _ in range(cfg.max_steps):
        a = ctl.act()                                   # updates tracker and pad sensor
        trk = ctl.tracker
        if student is not None:
            student.update()
            trk = student
        st = obsb.state(trk, ctl.pad)
        lab_d = encode_action(trk, ctl.hand, ctl.hand_yaw, a[6], ctl.phase in FREE_PHASES)
        frames.append((np.asarray(st, np.float32), obs.get("front"), obs.get("wrist"),
                       np.asarray(lab_d, np.float32), np.asarray(a, np.float32), float(obs["grip_force"])))
        obs, _ = env.step(a)
        if ctl.finished:
            tail += 1
            if tail > 10:
                break
    res = env.evaluate()
    return seed, cfg.speed, res, (frames if res["success"] else None)   # no images back for failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", default="results_balls/press_fit.json")
    ap.add_argument("--teacher", choices=["force", "teacher", "oracle"], default="force")
    ap.add_argument("--F", type=float, default=0.5, help="force threshold, N (--teacher force / oracle)")
    ap.add_argument("--timestep", type=float, default=1 / 4800, help="s; 1/9600 for the no-tear material")
    ap.add_argument("--crush-set", type=float, default=3.0, help="mm, 夾散 rule (only labels the fails)")
    ap.add_argument("--v", type=float, default=0.010, help="closing speed, m/s")
    ap.add_argument("--n", type=int, default=200, help="number of successful demos")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speeds", type=float, nargs="+", default=list(BELT_SPEEDS))
    ap.add_argument("--vel-err", type=float, default=0.05)
    ap.add_argument("--out-D", default="data/balls_D")
    ap.add_argument("--out-F", default="data/balls_F")
    ap.add_argument("--arm-lag", type=float, default=0.0, help="s; the arm executes commands this late (real Cello ~0.13)")
    ap.add_argument("--dry-run", action="store_true", help="roll out and check, write nothing")
    args = ap.parse_args()
    mat_json = args.mat if args.mat and Path(args.mat).exists() else None
    sc = SceneCfg()
    dss = {}
    if not args.dry_run:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        for var, out in (("D", Path(args.out_D)), ("F", Path(args.out_F))):
            if out.exists():
                shutil.rmtree(out)
            dss[var] = LeRobotDataset.create(
                repo_id=f"local/{out.name}", fps=FPS, root=out, robot_type="starai_cello",
                features=features(var, sc.img_h, sc.img_w), use_videos=True, image_writer_threads=8)
    jobs = [(args.seed * 1_000_000 + i, tuple(args.speeds), args.vel_err) for i in range(6 * args.n + 20)]
    saved = tried = 0
    fails = {}
    t0 = time.time()
    pool = mp.get_context("spawn").Pool(args.workers, initializer=_init,
                                        initargs=(mat_json, args.teacher, args.F, args.v, args.timestep,
                                                  args.crush_set / 1000, args.arm_lag))
    # at most 2 x workers rollouts in flight: writing the videos is slower than the rollouts, and an
    # unbounded imap queued every finished demo (~115 MB of images each) until the job ran out of
    # memory (killed at ~60 demos, 2026-12-08)
    pending, it = deque(), iter(jobs)

    def submit():
        j = next(it, None)
        if j is not None:
            pending.append(pool.apply_async(_roll, (j,)))

    for _ in range(2 * args.workers):
        submit()
    try:
        while pending:
            seed, speed, res, frames = pending.popleft().get()
            submit()
            tried += 1
            if frames is None:
                fails[res["fail"]] = fails.get(res["fail"], 0) + 1
                print(f"  skip failed demo seed {seed}: {res['fail']}", flush=True)
                continue
            st0 = frames[0][0]
            assert st0.shape == (len(state_names()),) and frames[0][3].shape == (9,) and frames[0][4].shape == (7,)
            for var, k in (("D", 3), ("F", 4)):
                if var in dss:
                    for f in frames:
                        dss[var].add_frame({"observation.state": f[0], "action": f[k],
                                            "observation.images.front": f[1], "observation.images.wrist": f[2],
                                            "observation.grip_force": np.array([f[5]], np.float32), "task": TASK})
                    dss[var].save_episode()
            saved += 1
            print(f"[{saved}/{args.n}] seed {seed} len={len(frames)} v={speed} set={res['perm_set_mm']:.2f}mm "
                  f"comp={res['max_comp_mm']:.2f}mm F={res['peak_force_N']:.2f}N  ({time.time()-t0:.0f}s)", flush=True)
            if saved >= args.n:
                break
    finally:
        pool.terminate()
    for ds in dss.values():
        if hasattr(ds, "finalize"):
            ds.finalize()
    print(f"saved {saved}/{tried} demos (teacher success {saved / max(tried, 1):.0%}; fails {fails})"
          + ("" if args.dry_run else f" to {args.out_D}, {args.out_F}"))


if __name__ == "__main__":
    main()

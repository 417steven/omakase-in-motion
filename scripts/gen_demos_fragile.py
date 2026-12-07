"""Teacher demonstrations for the learned groups D and F (plan W5) as a LeRobotDataset.

  D  tracking is computed: action = 9-dim decomposed label (same format as variant T:
     [rel xyz to the tracked sushi | abs xyz | yaw | gripper | free_flag]); at test time
     DecomposedController adds the NoisyTracker's position back.
  F  tracking is learned: action = 7 joint commands (deg) + gripper, like variant A.

Both see exactly the same observation (omakase.fragile.FragileObs + front / wrist images), the
same teacher (Teacher, 10 mm/s) and - with the same --seed - the very same episodes, so the only
difference between the two datasets is the action label. Only successful demos are kept.
Training tightness is t in [0.2, 0.8] (plan W6: 0.1 and 0.9 are held out).

  python scripts/gen_demos_fragile.py --variant D --n 200 --out data/fragile_D
  python scripts/gen_demos_fragile.py --variant F --n 200 --out data/fragile_F
  python scripts/gen_demos_fragile.py --variant D --n 3 --dry-run        # no LeRobot needed
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np

from omakase.env import FPS, JOINT_NAMES, EpisodeCfg
from omakase.fragile import BELT_SPEEDS, FRAGILE_FEATS, T_TRAIN, FragileObs, FragileParams, FragileSushiEnv
from omakase.grasp import GraspController, Teacher
from omakase.tracker import ACTION_NAMES, TRACK_FEATS, encode_action

TASK = "Pick the rice-only sushi from the moving conveyor and put it on the plate without breaking it."
FREE_PHASES = ("wait", "lift", "transfer", "lower", "release", "retreat", "done")


def state_names():
    return [f"{n}.pos" for n in JOINT_NAMES] + TRACK_FEATS + FRAGILE_FEATS


def features(variant, h, w):
    act = ACTION_NAMES if variant == "D" else [f"{n}.pos" for n in JOINT_NAMES]
    return {
        "observation.state": {"dtype": "float32", "shape": (len(state_names()),), "names": state_names()},
        "action": {"dtype": "float32", "shape": (len(act),), "names": act},
        "observation.images.front": {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]},
        "observation.images.wrist": {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]},
        # bookkeeping, not a policy input (the plan forbids force sensors)
        "observation.grip_force": {"dtype": "float32", "shape": (1,), "names": ["true_contact_force_N"]},
    }


def episode(seed, rng, speeds, t_range, vel_err):
    """same construction as eval_fragile.episode_cfg, but belt speed drawn from `speeds`"""
    import math
    r = np.random.default_rng(seed)
    yaw = float(r.choice([0.0, math.pi / 4, math.pi / 2]) + r.normal(0, 0.08))
    cfg = EpisodeCfg(speed=float(rng.choice(speeds)), sushi="shari", yaw=yaw,
                     start_dist=0.30 + float(r.uniform(-0.02, 0.02)), seed=seed, max_steps=20 * FPS)
    fp = FragileParams.sample(np.random.default_rng(seed + 11), t_range=t_range, vel_err=vel_err)
    return cfg, fp


def rollout(env, ctl, obsb, cfg, fp, variant):
    obs = env.reset(cfg, fp)
    ctl.reset(np.random.default_rng(cfg.seed + 23))
    obsb.reset(np.random.default_rng(cfg.seed + 31))
    frames, tail = [], 0
    for _ in range(cfg.max_steps):
        a = ctl.act()                                   # updates tracker and pad sensor
        st = obsb.state(ctl.tracker, ctl.pad)
        if variant == "D":
            label = encode_action(ctl.tracker, ctl.hand, ctl.hand_yaw, a[6], ctl.phase in FREE_PHASES)
        else:
            label = a
        frames.append((st, obs.get("front"), obs.get("wrist"), np.asarray(label, np.float32), obs["grip_force"]))
        obs, _ = env.step(a)
        if ctl.finished:
            tail += 1
            if tail > 10:
                break
    return frames, env.evaluate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["D", "F"])
    ap.add_argument("--n", type=int, default=200, help="number of successful demos")
    ap.add_argument("--out", default=None)
    ap.add_argument("--repo-id", default=None)
    ap.add_argument("--seed", type=int, default=0, help="training episodes use seeds seed*1e6 + i (test uses 50000+)")
    ap.add_argument("--speeds", type=float, nargs="+", default=list(BELT_SPEEDS))
    ap.add_argument("--t-range", type=float, nargs=2, default=list(T_TRAIN))
    ap.add_argument("--vel-err", type=float, default=0.05)
    ap.add_argument("--teacher-v", type=float, default=0.010, help="teacher closing speed, m/s")
    ap.add_argument("--dry-run", action="store_true", help="roll out and check, write nothing")
    args = ap.parse_args()

    env = FragileSushiEnv(pad="spring", render=True, cameras=("front", "wrist"))
    ctl = GraspController(env, Teacher(v=args.teacher_v))
    env.home_q = ctl.home_q()
    obsb = FragileObs(env)
    ds = None
    out = Path(args.out or f"data/fragile_{args.variant}")
    if not args.dry_run:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        if out.exists():
            shutil.rmtree(out)
        ds = LeRobotDataset.create(
            repo_id=args.repo_id or f"local/{out.name}", fps=FPS, root=out, robot_type="starai_cello",
            features=features(args.variant, env.scene.img_h, env.scene.img_w),
            use_videos=True, image_writer_threads=8)
    rng = np.random.default_rng(args.seed)
    saved = tried = 0
    t0 = time.time()
    while saved < args.n:
        cfg, fp = episode(args.seed * 1_000_000 + tried, rng, args.speeds, tuple(args.t_range), args.vel_err)
        frames, res = rollout(env, ctl, obsb, cfg, fp, args.variant)
        tried += 1
        if not res["success"]:
            print(f"  skip failed demo {tried}: {res['fail']}", flush=True)
            continue
        if ds is not None:
            for st, front, wrist, a, gf in frames:
                ds.add_frame({"observation.state": st, "action": a,
                              "observation.images.front": front, "observation.images.wrist": wrist,
                              "observation.grip_force": np.array([gf], np.float32), "task": TASK})
            ds.save_episode()
        else:
            st0, a0 = frames[0][0], frames[0][3]
            assert st0.shape == (len(state_names()),) and a0.shape == ((9,) if args.variant == "D" else (7,))
            assert frames[0][1].shape == (env.scene.img_h, env.scene.img_w, 3)
        saved += 1
        print(f"[{saved}/{args.n}] len={len(frames)} t={fp.t:.2f} v={cfg.speed} "
              f"max_comp={res['max_comp_mm']:.2f}/{res['break_comp_mm']:.2f}mm  ({time.time()-t0:.0f}s)", flush=True)
    if ds is not None and hasattr(ds, "finalize"):
        ds.finalize()
    print(f"saved {saved}/{tried} demos" + ("" if args.dry_run else f" to {out}"))


if __name__ == "__main__":
    main()

"""Generate scripted demonstrations as a LeRobotDataset (same schema as the real Cello).

Variants (slide p.20 / Beyond Implicit Force):
  A  action = leader (Violin) command                       -> default, like real teleop
  B  action = follower (Cello) actual position at t+1       -> "remove the angle difference"
  C  like A, observation.state also contains motor effort    -> "add motor current"
  T  GEM-style decomposition (omakase/tracker.py): state += tracker features,
     action = 9-dim [rel xyz to tracked sushi | abs xyz | yaw | grip | free_flag]

Same --seed gives identical episodes for every variant, so A/B/C are directly comparable.
Only successful demos are saved (slide p.30: 失敗的示範不要存).

  python scripts/gen_demos.py --n 100 --variant A --out data/sushi_A
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np

from omakase.env import FPS, JOINT_NAMES, SushiEnv, EpisodeCfg
from omakase.expert import ScriptedExpert, Style

TASK = "Pick the sushi from the moving conveyor and put it on the plate without crushing it."


def features(variant, h, w):
    from omakase.tracker import ACTION_NAMES, TRACK_FEATS
    names = [f"{n}.pos" for n in JOINT_NAMES]
    state_names = names + ([f"{n}.effort" for n in JOINT_NAMES] if variant == "C" else []) \
        + (TRACK_FEATS if variant == "T" else [])
    act_names = ACTION_NAMES if variant == "T" else names
    f = {
        "observation.state": {"dtype": "float32", "shape": (len(state_names),), "names": state_names},
        "action": {"dtype": "float32", "shape": (len(act_names),), "names": act_names},
        "observation.images.front": {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]},
        "observation.images.wrist": {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]},
        # bookkeeping, not used by the policies
        "observation.grip_force": {"dtype": "float32", "shape": (1,), "names": ["grip_force_N"]},
    }
    return f


FREE_PHASES = ("wait", "lift", "transfer", "lower", "release", "retreat", "done")


def rollout(env, ex, cfg, rng, tracker=None):
    ex.style = Style.sample(rng, cfg.sushi)
    obs = env.reset(cfg)
    ex.reset()
    if tracker is not None:
        from omakase.tracker import encode_action
        tracker.reset(cfg.seed + 3)
    frames = []
    tail = 0
    for t in range(cfg.max_steps):
        if tracker is not None:
            tracker.update()
            obs["track"] = tracker.features(env.data.site_xpos[env.tcp].copy())
        a = ex.act()
        label = a
        if tracker is not None:   # store the decomposed label, but drive the robot with the joints
            label = encode_action(tracker, ex.last_cmd_pos, ex.last_yaw, a[6], ex.phase in FREE_PHASES)
        frames.append((obs, label))
        obs, _ = env.step(a)
        if ex.finished:
            tail += 1
            if tail > 10:
                break
    frames.append((obs, None))   # final obs, needed for variant B
    return frames, env.evaluate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="number of successful episodes")
    ap.add_argument("--variant", default="A", choices=list("ABCT"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--repo-id", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", default=None, choices=[None, "slow", "medium", "fast"])
    ap.add_argument("--sushi", default=None, choices=[None, "nigiri", "tamago"])
    ap.add_argument("--start", default=None, choices=[None, "near", "mid", "far"])
    ap.add_argument("--dr", type=float, default=0.0, help="domain randomization level (0 = off, 1 = default)")
    ap.add_argument("--dr-v2", action="store_true", help="use the wider v2 randomization (omakase/randomize.py)")
    ap.add_argument("--dr-range", type=float, nargs=2, default=None,
                    help="sample the DR level per episode uniformly in [lo, hi] (overrides --dr per episode)")
    ap.add_argument("--phys-cap", type=float, default=1.25, help="v2: physics ranges stop growing past this level")
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out = Path(args.out or f"data/sushi_{args.variant}")
    if out.exists():
        shutil.rmtree(out)
    env = SushiEnv()
    if args.dr > 0 or args.dr_range:
        from omakase.randomize import DomainRandomizer, DRCfg
        env.dr = DomainRandomizer(DRCfg.make_v2() if args.dr_v2 else None, level=args.dr or 1.0,
                                  phys_cap=args.phys_cap if args.dr_v2 else None)
    lvl_rng = np.random.default_rng(args.seed + 12345)
    rng = np.random.default_rng(args.seed)
    ex = ScriptedExpert(env, rng=rng)
    env.home_q = ex.home_q()
    tracker = None
    if args.variant == "T":
        from omakase.tracker import SushiTracker
        tracker = SushiTracker(env)
    ds = LeRobotDataset.create(
        repo_id=args.repo_id or f"local/{out.name}", fps=FPS, root=out, robot_type="starai_cello",
        features=features(args.variant, env.scene.img_h, env.scene.img_w),
        use_videos=True, image_writer_threads=8,
    )
    saved = tried = 0
    t0 = time.time()
    while saved < args.n:
        cfg = EpisodeCfg.sample(rng, speed=args.speed, sushi=args.sushi, start=args.start)
        if args.dr_range:
            env.dr.level = float(lvl_rng.uniform(*args.dr_range))
        frames, res = rollout(env, ex, cfg, rng, tracker)
        tried += 1
        if not res["success"]:
            print(f"  skip failed demo {tried}: {res}")
            continue
        for i, (obs, a) in enumerate(frames[:-1]):
            if args.variant == "B":
                a = frames[i + 1][0]["state"]
            st = obs["state"]
            if args.variant == "C":
                st = np.concatenate([st, obs["effort"]])
            if args.variant == "T":
                st = np.concatenate([st, obs["track"]])
            ds.add_frame({
                "observation.state": st.astype(np.float32),
                "action": np.asarray(a, np.float32),
                "observation.images.front": obs["front"],
                "observation.images.wrist": obs["wrist"],
                "observation.grip_force": np.array([obs["grip_force"]], np.float32),
                "task": TASK,
            })
        ds.save_episode()
        saved += 1
        print(f"[{saved}/{args.n}] len={len(frames)-1} {cfg.sushi} v={cfg.speed} start={cfg.start_dist:.2f} "
              f"peak={res['peak_grip_N']:.2f}N  ({time.time()-t0:.0f}s)", flush=True)
    if hasattr(ds, "finalize"):
        ds.finalize()
    print(f"saved {saved}/{tried} demos to {out}")


if __name__ == "__main__":
    main()

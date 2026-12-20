"""Step 7c: policy D in sim with the timing of the real arm, before running it on hardware.

Real constraints that the sim evaluation (scripts/eval_policy_fragile.py: a new inference every
control step, instant actuation) does not have:
  * inference takes ~0.24 s (8 control steps at 30 Hz) -> chunked, asynchronous execution: an
    inference started from the observation of step k delivers its 63-step chunk at step k + L; the
    actions for steps k+L, k+L+1, ... (chunk index L, L+1, ...) are executed until the next chunk;
  * the arm follows its command ~0.2 s late -> joint commands applied D steps late;
  * compensation: the tracking base (sushi + v * TAU) is led by an extra `lead` seconds.
Tracking-mode actions are relative to the tracked sushi at execution time, so a chunk stays aimed
at the moving sushi while it is being executed.

  D:\\Pendulum-data\\RPL\\Scripts\\python.exe sim_async_eval.py --mode every --n 10          # reference
  D:\\Pendulum-data\\RPL\\Scripts\\python.exe sim_async_eval.py --mode async --latency 8 --delay 6 --lead 0.2 --n 10
Final ball-sushi material (what D was trained on; ~40-60 min per episode, run seeds in parallel):
  ... sim_async_eval.py --balls --seeds 50000 50001 --mode async --latency 8 --delay 6 --lead 0.2
Ball episodes are scored like the group's final numbers (balls_rescore --set none --plate): success =
on the plate in one piece. The every-step reference on the balls already exists (Steven,
evals/2026-12-19_r3_082/policies/D_v*_episodes.csv, seeds 50000-50009, t 0.5): D 21/30.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OMAKASE = (HERE.parent if (HERE.parent / "omakase").is_dir() else HERE.parent / "omakase-in-motion")
sys.path.insert(0, str(OMAKASE))
sys.path.insert(0, str(OMAKASE / "scripts"))
DEFAULT_POLICY = r"D:\Pendulum-data\models\r3_082\diffusion_r3_082_D_s0"


class LeadTracker:
    """the tracker as DecomposedController sees it: base led by `lead` extra seconds"""

    def __init__(self, tracker, lead):
        self.tracker, self.lead = tracker, lead

    def base(self):
        b = self.tracker.base()
        if b is None or self.lead == 0:
            return b
        b = b.copy()
        b[:2] += self.tracker.v * self.lead
        return b


class ChunkRunner:
    """chunked execution with an emulated inference latency of `latency` control steps"""

    def __init__(self, policy, pre, post, n_obs, latency, every):
        self.policy, self.pre, self.post = policy, pre, post
        self.n_obs, self.latency, self.every = n_obs, latency, every

    def reset(self):
        self.obs = deque(maxlen=self.n_obs)
        self.chunk, self.chunk_k = None, None          # chunk in use and the step its observation came from
        self.pending = None                            # (chunk, obs step) not yet delivered
        self.k = 0
        self.n_inf, self.t_inf = 0, []

    def _infer(self):
        import torch
        b = {key: torch.stack([o[key] for o in self.obs], dim=1) for key in self.obs[0]}
        tic = time.perf_counter()
        with torch.inference_mode():
            a = self.policy.diffusion.generate_actions(b)          # (1, n_action_steps, A), normalized
            a = self.post(a[0])                                    # (n, A) unnormalized
        self.t_inf.append(time.perf_counter() - tic)
        self.n_inf += 1
        return a.float().cpu().numpy()

    def step(self, batch):
        """batch = this step's raw observation; returns the action to execute now (or None)"""
        import torch
        b = self.pre(dict(batch))
        b = {k: v for k, v in b.items() if isinstance(v, torch.Tensor) and k.startswith("observation.")}
        img_keys = sorted(k for k in b if k.startswith("observation.images."))
        o = {"observation.state": b["observation.state"],
             "observation.images": torch.stack([b[k] for k in img_keys], dim=-4)}
        if not self.obs:
            for _ in range(self.n_obs):
                self.obs.append(o)
        else:
            self.obs.append(o)
        if self.pending is not None and self.k >= self.pending[1] + self.latency:
            self.chunk, self.chunk_k = self.pending
            self.pending = None
        due = self.chunk is None and self.pending is None or \
            (self.pending is None and self.k - (self.chunk_k or 0) >= self.every)
        if due:
            self.pending = (self._infer(), self.k)
            if self.latency == 0:
                self.chunk, self.chunk_k = self.pending
                self.pending = None
        act = None
        if self.chunk is not None:
            i = min(self.k - self.chunk_k, len(self.chunk) - 1)
            act = self.chunk[i]
        self.k += 1
        return act


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default=DEFAULT_POLICY)
    ap.add_argument("--mode", choices=("every", "async"), default="async")
    ap.add_argument("--latency", type=int, default=8, help="inference latency in control steps (async)")
    ap.add_argument("--every", type=int, default=8, help="start a new inference this many steps after the last")
    ap.add_argument("--delay", type=int, default=0, help="actuation delay in control steps")
    ap.add_argument("--grip-delay", type=int, default=None, help="gripper actuation delay (default = --delay)")
    ap.add_argument("--lead", type=float, default=0.0, help="extra tracking lead, s")
    ap.add_argument("--ddim-steps", type=int, default=10)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--t", type=float, default=0.5)
    ap.add_argument("--speed", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=50_000)
    ap.add_argument("--name", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", help="explicit seeds (instead of --seed/--n)")
    ap.add_argument("--balls", action="store_true", help="final ball-sushi material r3_082")
    ap.add_argument("--mat", default=str(OMAKASE / "fits" / "2026-12-16_fit_joint29" / "press_fit.json"))
    ap.add_argument("--timestep", type=float, default=3.223454519070822e-05)
    ap.add_argument("--crush-set", type=float, default=1000.0, help="mm; 1000 = no crush rule (final scoring)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch
    from omakase.expert import IK
    from omakase.fragile import FragileObs, FragileParams, FragileSushiEnv, NoisyTracker, PadSensor
    from omakase.grasp import GraspController, Teacher
    from omakase.tracker import DecomposedController
    from eval_fragile import episode_cfg
    from eval_policy import load_policy
    from eval_policy_fragile import batch as make_batch

    n_steps = 1 if args.mode == "every" else 63
    policy, pre, post, cfg = load_policy(args.policy, args.device, None, n_steps, args.ddim_steps)
    if args.balls:
        from omakase.balls import BallSushiEnv
        from eval_balls import load_mat, world_kw
        env = BallSushiEnv(pad="spring", mat=load_mat(args.mat), render=True, cameras=("front", "wrist"),
                           timestep=args.timestep, crush_set=args.crush_set / 1000, **world_kw(args.mat))
    else:
        env = FragileSushiEnv(pad="spring", render=True, cameras=("front", "wrist"))
    env.home_q = GraspController(env, Teacher()).home_q()
    tracker, pad, obsb, ik = NoisyTracker(env), PadSensor(), FragileObs(env), IK(env)
    ctl = DecomposedController(env, LeadTracker(tracker, args.lead), ik)
    runner = ChunkRunner(policy, pre, post, cfg.n_obs_steps, args.latency if args.mode == "async" else 0,
                         args.every if args.mode == "async" else 1)
    gd = args.delay if args.grip_delay is None else args.grip_delay
    name = args.name or (f"{args.mode}_L{args.latency}_E{args.every}_d{args.delay}g{gd}_lead{args.lead}"
                         if args.mode == "async" else f"every_d{args.delay}_lead{args.lead}")
    out = HERE / "logs" / "sim_async"
    out.mkdir(parents=True, exist_ok=True)
    if args.balls:
        name = "balls_" + name
    seeds = args.seeds or [args.seed + i for i in range(args.n)]
    rows, ok = [], 0
    for seed in seeds:
        ecfg = episode_cfg(seed, args.speed)
        fp = FragileParams.sample(np.random.default_rng(seed + 11), t=args.t, vel_err=0.05)
        obs = env.reset(ecfg, fp)
        r = np.random.default_rng(seed + 23)
        tracker.reset(np.random.default_rng(r.integers(1 << 31)))
        pad.reset(np.random.default_rng(r.integers(1 << 31)))
        obsb.reset(np.random.default_rng(seed + 31))
        ctl.reset()
        policy.reset()
        runner.reset()
        hold = np.concatenate([np.rad2deg(env.home_q), [0.0]]).astype(np.float32)
        nq = max(args.delay, gd) + 1
        delay_q = deque([hold] * nq, maxlen=nq)
        grip_max, tic = 0.0, time.time()
        for k in range(ecfg.max_steps):
            tracker.update()
            pad.update(float(env.pad_comp().mean()))
            st = obsb.state(tracker, pad)
            a = runner.step(make_batch(st, obs, args.device))
            cmd = delay_q[0] if a is None else ctl(np.asarray(a, np.float64))
            raw = float(cmd[6])
            delay_q.appendleft(np.asarray(cmd, np.float32))
            if env.max_lift > 0.03:
                grip_max = max(grip_max, raw)
                if raw < grip_max - 10:
                    env.mark_release()
            applied = np.concatenate([delay_q[args.delay][:6], [delay_q[gd][6]]]).astype(np.float32)
            obs, _ = env.step(applied)
            if env.release_t is not None and env.data.time - env.release_t > 1.0:
                break
        res = env.evaluate()
        if args.balls:                   # the group's final rule: on the plate in one piece
            from balls_rescore import on_plate, reclassify
            ok_plate = on_plate(res)
            fail = None if ok_plate else (reclassify(res, None, False) or "off_plate")
            res = dict(res, success=ok_plate, fail=fail)
        ok += bool(res["success"])
        row = {"setting": name, "seed": seed, "success": int(bool(res["success"])), "fail": res.get("fail"),
               "n_inference": runner.n_inf, "steps": k + 1, "wall_s": round(time.time() - tic, 1),
               "infer_ms": round(1000 * float(np.mean(runner.t_inf)), 1)}
        rows.append(row)
        print(f"{name} seed {seed}: {'OK ' if row['success'] else 'FAIL'} {str(res.get('fail')):10s} "
              f"inferences {runner.n_inf}/{k + 1} steps, {row['wall_s']} s", flush=True)
    path = out / (f"{name}.csv" if not args.seeds else f"{name}_s{seeds[0]}-{seeds[-1]}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{name}: success {ok}/{len(seeds)}  ({path})")


if __name__ == "__main__":
    main()

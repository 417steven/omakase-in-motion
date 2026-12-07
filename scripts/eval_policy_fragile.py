"""Evaluate a trained D or F policy on the fragile sushi (plan W6).

Uses the SAME test episodes as eval_fragile.py (seed 50000 + i, same sushi for every group) and
writes the same CSV columns, so the rows can be pooled with the A / B / C / teacher results.
The policy is re-queried every step (plan W5: 每一步都重新推論):
ACT with --temporal-ensemble, Diffusion with --n-action-steps 1.

  python scripts/eval_policy_fragile.py outputs/dp_fragile_D_s0/checkpoints/last/pretrained_model \
      --name D_dp_s0 --n 50 --ddim-steps 10 --n-action-steps 1 --out results_fragile_DF/D_dp_s0

The variant is read from the policy's action size (9 = D, decomposed; 7 = F, joints).

--grip-rule F: the policy moves the arm, but the gripper stops by group C's force rule
(omakase.grasp.ForceGuard, F newtons, --grip-rule-v m/s). Rows get group "D_rule" / "F_rule".
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from omakase.fragile import BELT_SPEEDS, FAIL_LABELS, T_GRID, FragileObs, FragileParams, FragileSushiEnv, \
    NoisyTracker, PadSensor
from omakase.expert import IK
from omakase.grasp import ForceGuard, GraspController, Teacher
from omakase.tracker import DecomposedController

from eval_fragile import episode_cfg            # noqa: E402  (same folder)
from eval_policy import load_policy             # noqa: E402
from gen_demos_fragile import TASK               # noqa: E402


def batch(st, obs, device):
    b = {"observation.state": torch.from_numpy(st).float()[None].to(device), "task": [TASK]}
    for cam in ("front", "wrist"):
        b[f"observation.images.{cam}"] = (torch.from_numpy(obs[cam]).permute(2, 0, 1).float() / 255.0)[None].to(device)
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--name", required=True, help="label written to the CSV 'setting' column, e.g. D_dp_s0")
    ap.add_argument("--n", type=int, default=50, help="episodes per (t, belt speed)")
    ap.add_argument("--t", type=float, nargs="+", default=list(T_GRID))
    ap.add_argument("--speed", type=float, nargs="+", default=list(BELT_SPEEDS))
    ap.add_argument("--seed", type=int, default=50_000)
    ap.add_argument("--vel-err", type=float, default=0.05)
    ap.add_argument("--temporal-ensemble", type=float, default=None)
    ap.add_argument("--n-action-steps", type=int, default=None)
    ap.add_argument("--ddim-steps", type=int, default=None)
    ap.add_argument("--grip-rule", type=float, default=None,
                    help="force threshold (N): the gripper stops by group C's rule instead of the policy")
    ap.add_argument("--grip-rule-v", type=float, default=0.010, help="closing speed limit for --grip-rule, m/s")
    ap.add_argument("--videos", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    policy, pre, post, pcfg = load_policy(args.policy, args.device, args.temporal_ensemble,
                                          args.n_action_steps, args.ddim_steps)
    adim = pcfg.output_features["action"].shape[0]
    variant = "D" if adim == 9 else "F"
    env = FragileSushiEnv(pad="spring", render=True, cameras=("front", "wrist"))
    env.home_q = GraspController(env, Teacher()).home_q()
    tracker, pad, obsb, ik = NoisyTracker(env), PadSensor(), FragileObs(env), IK(env)
    ctl = DecomposedController(env, tracker, ik) if variant == "D" else None
    guard = ForceGuard(env, pad, F=args.grip_rule, v=args.grip_rule_v) if args.grip_rule else None
    group = variant + ("_rule" if guard else "")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows, t0, ep = [], time.time(), 0
    for t in args.t:
        for speed in args.speed:
            for i in range(args.n):
                seed = args.seed + i
                cfg = episode_cfg(seed, speed)
                fp = FragileParams.sample(np.random.default_rng(seed + 11), t=t, vel_err=args.vel_err)
                obs = env.reset(cfg, fp)
                # same sensor seeds as the scripted groups (GraspController draws tracker, then pad)
                r = np.random.default_rng(seed + 23)
                tracker.reset(np.random.default_rng(r.integers(1 << 31)))
                pad.reset(np.random.default_rng(r.integers(1 << 31)))
                obsb.reset(np.random.default_rng(seed + 31))
                if ctl is not None:
                    ctl.reset()
                if guard is not None:
                    guard.reset()
                policy.reset()
                frames, t_inf, grip_max = [], [], 0.0
                for k in range(cfg.max_steps):
                    tracker.update()
                    pad.update(float(env.pad_comp().mean()))
                    st = obsb.state(tracker, pad)
                    tic = time.perf_counter()
                    with torch.inference_mode():
                        a = post(policy.select_action(pre(batch(st, obs, args.device))))
                    t_inf.append(time.perf_counter() - tic)
                    a = a.squeeze(0).float().cpu().numpy()
                    if ctl is not None:
                        a = ctl(a)
                    raw = float(a[6])
                    if guard is not None:
                        a[6] = guard(raw)
                    # the policy has no explicit "release" signal: call it a release when the gripper
                    # command (the policy's own, before any guard) opens 10 units below its maximum
                    # after the sushi was lifted
                    if env.max_lift > 0.03:
                        grip_max = max(grip_max, raw)
                        if raw < grip_max - 10:
                            env.mark_release()
                    obs, _ = env.step(a)
                    if ep < args.videos and k % 2 == 0:
                        frames.append(np.concatenate([env.render("overview"), obs["front"], obs["wrist"]], 1))
                    if env.release_t is not None and env.data.time - env.release_t > 1.0:
                        break
                res = env.evaluate()
                row = dict(group=group, setting=args.name, pad="spring", seed=seed, t=t, belt_speed=speed,
                           vel_err_range=args.vel_err, width_mm=round(1000 * fp.width, 3),
                           offset_mm=round(1000 * fp.offset, 3), mu=round(fp.mu, 3), k_whole=round(fp.k_whole, 1),
                           break_ratio=round(fp.break_ratio, 4), vel_err=round(fp.vel_err, 4))
                row.update(res)
                row.update(strategy=f"policy_{pcfg.type}" + ("+force_rule" if guard else ""),
                           infer_ms=round(1000 * float(np.mean(t_inf)), 2), sim_time_s=round(env.data.time, 2))
                if guard is not None:
                    row.update(guard.describe())
                rows.append(row)
                print(f"[{len(rows)}] t={t} v={speed} seed={seed} -> {res['fail'] or 'OK'} "
                      f"comp={res['max_comp_mm']:.2f}/{res['break_comp_mm']:.2f}  ({time.time()-t0:.0f}s)", flush=True)
                if frames:
                    import imageio
                    imageio.mimsave(out / f"ep{ep:03d}_t{t}_v{speed}.mp4", frames, fps=15)
                ep += 1
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    summ = {"policy": args.policy, "variant": variant, "group": group, "type": pcfg.type, "args": vars(args),
            "success": float(np.mean([r["success"] for r in rows])),
            "fails": {FAIL_LABELS[k or None]: n for k, n in Counter(r["fail"] for r in rows).items()},
            "per_speed": {str(s): float(np.mean([r["success"] for r in rows if r["belt_speed"] == s])) for s in args.speed},
            "per_t": {str(t): float(np.mean([r["success"] for r in rows if r["t"] == t])) for t in args.t}}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summ[k] for k in ("variant", "success", "fails", "per_speed", "per_t")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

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
from omakase.env import FPS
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


class AsyncChunks:
    """Real-arm style background inference for Diffusion Policy. Every `replan` control steps an inference
    starts from the current observation; its chunk arrives `delay` steps later and is used from there on
    (its first `delay` actions, meant for the time it was running, are skipped). Until then the previous
    chunk keeps running. The first chunk of an episode is used at once (the arm waits for it at home)."""

    def __init__(self, policy, delay, replan):
        assert hasattr(policy, "predict_action_chunk"), "--infer-delay needs a Diffusion Policy"
        c = policy.config
        self.p, self.d = policy, delay
        self.R = max(replan or delay, delay, 1)
        n_max = c.horizon - c.n_obs_steps + 1
        assert self.d + self.R <= n_max, f"delay + replan must be <= {n_max} steps"
        c.n_action_steps = n_max

    def reset(self):
        self.k, self.cur, self.pending = 0, None, None

    def __call__(self, b):
        p = self.p
        p._queues["action"].append(None)       # select_action then only updates the observation history
        p.select_action(b)
        if self.pending is not None and self.k >= self.pending[0] + self.d:
            self.cur, self.pending = self.pending, None
        if self.k % self.R == 0:
            b2 = dict(b)
            if p.config.image_features:
                b2["observation.images"] = torch.stack([b[key] for key in p.config.image_features], dim=-4)
            self.pending = (self.k, p.predict_action_chunk(b2))
            if self.cur is None or self.d == 0:
                self.cur, self.pending = self.pending, None
        k0, chunk = self.cur
        a = chunk[:, min(self.k - k0, chunk.shape[1] - 1)]
        self.k += 1
        return a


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
    ap.add_argument("--trace", action="store_true",
                    help="write trace_<seed>_v<speed>.csv per episode: gripper command (policy / guard), opening, "
                         "pad forces, sushi lift and position relative to the pads (diagnosis, 2026-12-08)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--balls", default=None, help="ball sushi: material json (results_balls/press_fit.json); "
                    "one kind of sushi, so --t defaults to the single value 0.5 (only seeds the other draws)")
    ap.add_argument("--timestep", type=float, default=1 / 4800, help="ball sushi: s; 1/9600 for the no-tear material")
    ap.add_argument("--crush-set", type=float, default=3.0, help="ball sushi: mm, 夾散 rule")
    ap.add_argument("--residual", default=None,
                    help="group E: residual.pt from rl_residual_D.py, added (deterministic) to D's action")
    ap.add_argument("--arm-lag", type=float, default=0.0,
                    help="s; the arm executes each command this late (real Cello: ~0.13 s)")
    ap.add_argument("--lead", type=float, default=None,
                    help="s; tracking base predicted this far ahead (trained with omakase.tracker.TAU = 0.12; "
                         "the real arm used 0.2)")
    ap.add_argument("--infer-delay", type=float, default=0.0,
                    help="s; emulate background inference: a chunk planned from step k's observation is used "
                         "from step k + delay on, the old chunk runs meanwhile (real arm: ~0.27 s)")
    ap.add_argument("--replan", type=int, default=None,
                    help="with --infer-delay: start a new inference every this many control steps (>= delay)")
    ap.add_argument("--real-inputs", action="store_true",
                    help="feed what the real arm has: pad compression 0 (no pad sensor), sushi width fixed 25 mm")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    policy, pre, post, pcfg = load_policy(args.policy, args.device, args.temporal_ensemble,
                                          args.n_action_steps, args.ddim_steps)
    if args.lead is not None:
        import omakase.tracker as TR
        TR.TAU = args.lead
    lag_steps = int(round(args.arm_lag * FPS))
    chunker = AsyncChunks(policy, int(round(args.infer_delay * FPS)), args.replan) \
        if (args.infer_delay > 0 or args.replan) else None
    adim = pcfg.output_features["action"].shape[0]
    variant = "D" if adim == 9 else "F"
    if args.balls:
        from omakase.balls import BallSushiEnv
        from eval_balls import load_mat, world_kw
        env = BallSushiEnv(pad="spring", mat=load_mat(args.balls), render=True, cameras=("front", "wrist"),
                           timestep=args.timestep, crush_set=args.crush_set / 1000, **world_kw(args.balls))
        if list(args.t) == list(T_GRID):
            args.t = [0.5]
    else:
        env = FragileSushiEnv(pad="spring", render=True, cameras=("front", "wrist"))
    env.home_q = GraspController(env, Teacher()).home_q()
    tracker, pad, obsb, ik = NoisyTracker(env), PadSensor(), FragileObs(env), IK(env)
    ctl = DecomposedController(env, tracker, ik) if variant == "D" else None
    guard = ForceGuard(env, pad, F=args.grip_rule, v=args.grip_rule_v) if args.grip_rule else None
    group = variant + ("_rule" if guard else "")
    res_net = None
    if args.residual:
        import residual as R
        assert variant == "D", "--residual fine-tunes D"
        res_net, group = R.load(args.residual), "E" + ("_rule" if guard else "")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows, t0, ep = [], time.time(), 0
    for t in args.t:
        for speed in args.speed:
            for i in range(args.n):
                seed = args.seed + i
                cfg = episode_cfg(seed, speed)
                fp = FragileParams.sample(np.random.default_rng(seed + 11), t=t, vel_err=args.vel_err)
                obs = env.reset(cfg, fp)
                env.act_delay = lag_steps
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
                if chunker is not None:
                    chunker.reset()
                frames, t_inf, grip_max, trace = [], [], 0.0, []
                for k in range(cfg.max_steps):
                    tracker.update()
                    pad.update(float(env.pad_comp().mean()))
                    st = obsb.state(tracker, pad)
                    if args.real_inputs:                 # state ends with 5 opening, 5 pad, 5 width (mm)
                        st[-10:-5], st[-5:] = 0.0, 25.0
                    tic = time.perf_counter()
                    with torch.inference_mode():
                        b = pre(batch(st, obs, args.device))
                        a = post(chunker(b) if chunker is not None else policy.select_action(b))
                    t_inf.append(time.perf_counter() - tic)
                    a = a.squeeze(0).float().cpu().numpy()
                    a_pol = a.copy()                     # the policy's own output (D: 9-dim, before IK)
                    if res_net is not None:
                        if k % R.HOLD == 0:
                            u = res_net.act(R.features(st, a_pol, pad.force_est), deterministic=True)[0]
                        a, _ = R.apply(a_pol, u)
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
                    if args.trace:
                        pf = env.pad_forces()
                        mid = 0.5 * (env.data.geom_xpos[env.g_pl] + env.data.geom_xpos[env.g_pr])
                        rel = env.sushi_center() - mid
                        trace.append(dict(k=k, t=round(env.data.time, 4), raw=round(raw, 3), cmd=round(float(a[6]), 3),
                                          free=round(float(a_pol[8]), 3) if len(a_pol) > 8 else "",
                                          guard=guard.mode if guard is not None else "",
                                          opening_mm=round(1000 * env.opening(), 3),
                                          f_l=round(float(pf[0]), 4), f_r=round(float(pf[1]), 4),
                                          f_est=round(float(pad.force_est), 4),
                                          lift_mm=round(1000 * env.max_lift, 2),
                                          rel_x_mm=round(1000 * rel[0], 2), rel_y_mm=round(1000 * rel[1], 2),
                                          rel_z_mm=round(1000 * rel[2], 2)))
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
                if args.balls:     # deformation only (no 夾散 rule, 2026-12-08): the score we report
                    from balls_rescore import reclassify
                    row["fail_deform"] = reclassify(row, None, False) or None
                    row["success_deform"] = int(row["fail_deform"] is None)
                row.update(strategy=f"policy_{pcfg.type}" + ("+residual" if res_net is not None else "")
                           + ("+force_rule" if guard else ""),
                           infer_ms=round(1000 * float(np.mean(t_inf)), 2), sim_time_s=round(env.data.time, 2))
                if guard is not None:
                    row.update(guard.describe())
                rows.append(row)
                print(f"[{len(rows)}] t={t} v={speed} seed={seed} -> {res['fail'] or 'OK'} "
                      + (f"[deform-only: {row['fail_deform'] or 'OK'}, set {row.get('perm_set_mm', 0):.2f} mm] " if args.balls else "")
                      + f"comp={res['max_comp_mm']:.2f}/{res['break_comp_mm']:.2f}  ({time.time()-t0:.0f}s)", flush=True)
                if trace:
                    with open(out / f"trace_{seed}_v{speed}.csv", "w", newline="", encoding="utf-8") as f:
                        w = csv.DictWriter(f, fieldnames=list(trace[0])); w.writeheader(); w.writerows(trace)
                if frames:
                    import imageio
                    imageio.mimsave(out / f"ep{ep:03d}_t{t}_v{speed}.mp4", frames, fps=15)
                ep += 1
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    summ = {"policy": args.policy, "variant": "E" if res_net is not None else variant, "group": group, "type": pcfg.type, "args": vars(args),
            "success": float(np.mean([r["success"] for r in rows])),
            "fails": {FAIL_LABELS[k or None]: n for k, n in Counter(r["fail"] for r in rows).items()},
            "per_speed": {str(s): float(np.mean([r["success"] for r in rows if r["belt_speed"] == s])) for s in args.speed},
            "per_t": {str(t): float(np.mean([r["success"] for r in rows if r["t"] == t])) for t in args.t}}
    if args.balls:
        summ["success_deform"] = float(np.mean([r["success_deform"] for r in rows]))
        summ["fails_deform"] = {FAIL_LABELS[k]: n for k, n in Counter(r["fail_deform"] for r in rows).items()}
        summ["perm_set_mm_median"] = float(np.median([r.get("perm_set_mm") or 0.0 for r in rows]))
    (out / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summ[k] for k in ("variant", "success", "fails", "per_speed", "per_t", "success_deform",
                                            "fails_deform", "perm_set_mm_median") if k in summ}, ensure_ascii=False))


if __name__ == "__main__":
    main()

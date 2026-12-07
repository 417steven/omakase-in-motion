"""Roll out a trained LeRobot policy (ACT / Diffusion) in the sushi sim and score it.

  python scripts/eval_policy.py outputs/train/act_A/checkpoints/last/pretrained_model --n 30
  # ACT re-planning settings (slide p.13)
  ... --temporal-ensemble 0.01          # re-look every frame
  ... --n-action-steps 10               # re-look every 0.33 s
  # Diffusion speed-up (slide p.13)
  ... --ddim-steps 10
  # deployment guard from Beyond Implicit Force (slide p.20): gripper cmd <= actual + X
  ... --grip-cap 20
  # variant C policies need the effort appended to the state
  ... --with-effort

Writes a JSON summary (and optional mp4s) next to the checkpoint unless --out is given.
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np
import torch

from omakase.env import SPEEDS, EpisodeCfg, SushiEnv

TASK = "Pick the sushi from the moving conveyor and put it on the plate without crushing it."


def load_policy(path, device, te=None, n_action_steps=None, ddim_steps=None):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = device
    if cfg.type == "act":
        if te is not None:
            cfg.temporal_ensemble_coeff = te
            cfg.n_action_steps = 1
        elif n_action_steps is not None:
            cfg.n_action_steps = n_action_steps
    if cfg.type == "diffusion":
        if n_action_steps is not None:
            cfg.n_action_steps = n_action_steps
        if ddim_steps is not None:
            cfg.noise_scheduler_type = "DDIM"
            cfg.num_inference_steps = ddim_steps
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
    policy.to(device).eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=path,
        preprocessor_overrides={"device_processor": {"device": device}})
    return policy, pre, post, cfg


def to_batch(obs, device, with_effort, track=None):
    st = obs["state"]
    if with_effort:
        st = np.concatenate([st, obs["effort"]])
    if track is not None:
        st = np.concatenate([st, track])
    b = {"observation.state": torch.from_numpy(st).float()[None].to(device), "task": [TASK]}
    for cam in ("front", "wrist"):
        b[f"observation.images.{cam}"] = (torch.from_numpy(obs[cam]).permute(2, 0, 1).float() / 255.0)[None].to(device)
    return b


def jerk(states, fps=30):
    """mean |d^3 q / dt^3| of the arm joints (deg/s^3) - Fetch My Beer smoothness metric."""
    q = np.asarray(states)[:, :6]
    if len(q) < 4:
        return float("nan")
    j = np.diff(q, 3, axis=0) * fps ** 3
    return float(np.mean(np.abs(j)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=10_000)   # disjoint from training seeds
    ap.add_argument("--speed", default=None, choices=[None, *SPEEDS])
    ap.add_argument("--sushi", default=None)
    ap.add_argument("--start", default=None)
    ap.add_argument("--temporal-ensemble", type=float, default=None)
    ap.add_argument("--n-action-steps", type=int, default=None)
    ap.add_argument("--ddim-steps", type=int, default=None)
    ap.add_argument("--grip-cap", type=float, default=None,
                    help="limit gripper command to actual + X (gripper units, 4 units = 1 mm/finger)")
    ap.add_argument("--with-effort", action="store_true")
    ap.add_argument("--decomposed", action="store_true",
                    help="variant T policies: tracker features in, 9-dim decomposed action out")
    ap.add_argument("--dr-v2", action="store_true", help="evaluate with the wider v2 randomization")
    ap.add_argument("--dr", type=float, default=0.0, help="evaluate in a domain-randomized scene (level)")
    ap.add_argument("--videos", type=int, default=3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    policy, pre, post, pcfg = load_policy(args.policy, args.device, args.temporal_ensemble,
                                          args.n_action_steps, args.ddim_steps)
    env = SushiEnv()
    if args.dr > 0:
        from omakase.randomize import DomainRandomizer, DRCfg
        env.dr = DomainRandomizer(DRCfg.make_v2() if args.dr_v2 else None, level=args.dr,
                                  phys_cap=1.25 if args.dr_v2 else None)
    # start from the same hover pose as the demos (computed by the expert's IK)
    from omakase.expert import ScriptedExpert
    _ex = ScriptedExpert(env)
    env.home_q = _ex.home_q()
    tracker = ctrl = None
    if args.decomposed:
        from omakase.tracker import DecomposedController, SushiTracker
        tracker = SushiTracker(env)
        ctrl = DecomposedController(env, tracker, _ex.ik)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out or Path(args.policy) / "eval")
    out.mkdir(parents=True, exist_ok=True)
    results, per_cond = [], collections.defaultdict(list)
    t0 = time.time()
    for ep in range(args.n):
        cfg = EpisodeCfg.sample(rng, speed=args.speed, sushi=args.sushi, start=args.start)
        cfg.max_steps = 15 * 30
        obs = env.reset(cfg)
        policy.reset(); pre.reset() if hasattr(pre, "reset") else None
        if tracker is not None:
            tracker.reset(cfg.seed + 3); ctrl.reset()
        frames, states, t_inf = [], [], []
        for t in range(cfg.max_steps):
            tic = time.perf_counter()
            track = None
            if tracker is not None:
                tracker.update()
                track = tracker.features(env.data.site_xpos[env.tcp].copy())
            with torch.inference_mode():
                a = post(policy.select_action(pre(to_batch(obs, args.device, args.with_effort, track))))
            t_inf.append(time.perf_counter() - tic)
            a = a.squeeze(0).float().cpu().numpy()
            if ctrl is not None:
                a = ctrl(a)
            if args.grip_cap is not None:
                a[6] = min(a[6], obs["state"][6] + args.grip_cap)
            obs, done = env.step(a)
            states.append(obs["state"])
            if ep < args.videos and t % 2 == 0:
                frames.append(np.concatenate([env.render("overview"), obs["front"], obs["wrist"]], 1))
            # early stop: sushi resting on the drop-off plate and gripper open
            r = env.evaluate()
            if r["placed"] and obs["state"][6] < 20 and t > 60:
                break
        r = env.evaluate()
        r.update(ep=ep, sushi=cfg.sushi, speed=cfg.speed, start=round(cfg.start_dist, 3), steps=t + 1,
                 jerk=jerk(states), infer_ms=1000 * float(np.mean(t_inf)))
        results.append(r)
        per_cond[(cfg.sushi, cfg.speed)].append(r)
        print(f"[{ep+1}/{args.n}] {cfg.sushi:6s} v={cfg.speed} -> "
              f"{'OK ' if r['success'] else 'FAIL'} crushed={r['crushed']} dropped={r['dropped']} "
              f"missed={r['missed']} peak={r['peak_grip_N']:.2f}N ({time.time()-t0:.0f}s)", flush=True)
        if frames:
            import imageio
            imageio.mimsave(out / f"ep{ep:03d}.mp4", frames, fps=15)

    def summ(rs):
        return {k: float(np.mean([r[k] for r in rs])) for k in
                ("success", "crushed", "dropped", "missed", "placed", "peak_grip_N", "jerk", "infer_ms")}
    summary = {"policy": str(args.policy), "type": pcfg.type, "args": vars(args), "overall": summ(results),
               "per_condition": {f"{k[0]}@{k[1]}": summ(v) for k, v in per_cond.items()}, "episodes": results}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()

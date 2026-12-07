"""Diagnose why ACT misses: (1) closed-loop trace vs expert on the same episode,
(2) open-loop check on training data: does the policy predict the demo's actions at the start?

  python scripts/diagnose.py outputs/act_A/checkpoints/last/pretrained_model --data data/sushi_A
"""
import argparse, json, math
from pathlib import Path

import numpy as np
import torch

from omakase.env import EpisodeCfg, SushiEnv, START_DIST, SPEEDS
from omakase.expert import ScriptedExpert, Style
from scripts.eval_policy import load_policy, to_batch


def closed_loop(policy, pre, post, env, cfg, device, steps=240):
    obs = env.reset(cfg); policy.reset()
    rows = []
    for t in range(steps):
        with torch.inference_mode():
            a = post(policy.select_action(pre(to_batch(obs, device, False)))).squeeze(0).float().cpu().numpy()
        tcp = env.data.site_xpos[env.tcp].copy()
        sp = env.sushi_pose()[0]
        rows.append(dict(t=t / 30, grip_cmd=float(a[6]), grip=float(obs["state"][6]),
                         tcp=tcp.round(3).tolist(), sushi=sp.round(3).tolist(),
                         dist_xy=float(np.linalg.norm(tcp[:2] - sp[:2]))))
        obs, _ = env.step(a)
    return rows


def expert_trace(env, cfg, steps=240):
    rng = np.random.default_rng(0)
    ex = ScriptedExpert(env, rng=rng); env.home_q = ex.home_q(); ex.style = Style.sample(rng, cfg.sushi)
    env.reset(cfg); ex.reset()
    rows = []
    for t in range(steps):
        a = ex.act(); tcp = env.data.site_xpos[env.tcp].copy(); sp = env.sushi_pose()[0]
        rows.append(dict(t=t / 30, phase=ex.phase, grip_cmd=float(a[6]), tcp=tcp.round(3).tolist(),
                         dist_xy=float(np.linalg.norm(tcp[:2] - sp[:2]))))
        env.step(a)
    return rows


def open_loop(policy, pre, post, data, device, n_eps=100, k=30):
    """Fresh chunk at frame 0 of each training episode; error of the first k actions vs the demo."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("local/" + Path(data).name, root=data)
    out = []
    ep_idx = ds.meta.episodes["dataset_from_index"] if hasattr(ds.meta, "episodes") else None
    for e in range(min(n_eps, ds.num_episodes)):
        s = int(ds.meta.episodes[e]["dataset_from_index"])
        fr = ds[s]
        policy.reset()
        b = {"observation.state": fr["observation.state"][None].to(device), "task": [fr["task"]]}
        for cam in ("front", "wrist"):
            b[f"observation.images.{cam}"] = fr[f"observation.images.{cam}"][None].to(device)
        with torch.inference_mode():
            bb = pre(b)
            chunk = policy.predict_action_chunk(bb) if hasattr(policy, "predict_action_chunk") else None
            chunk = post(chunk[0]).float().cpu().numpy()   # (chunk, 7)
        gt = np.stack([ds[s + i]["action"].numpy() for i in range(k)])
        err = np.abs(chunk[:k] - gt).mean(0)
        # where did the demo's sushi start? infer from episode length is weak; use when the demo starts moving
        moved = np.argmax(np.abs(np.stack([ds[s + i]["action"].numpy() for i in range(0, 90, 3)])[:, :6]
                                 - gt[0, :6]).max(1) > 2.0) * 3
        out.append(dict(ep=e, arm_err_deg=float(err[:6].mean()), grip_err=float(err[6]),
                        demo_starts_moving_at_frame=int(moved),
                        pred_moves_by_frame30=float(np.abs(chunk[29, :6] - chunk[0, :6]).max()),
                        demo_moves_by_frame30=float(np.abs(gt[29, :6] - gt[0, :6]).max())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy"); ap.add_argument("--data", default="data/sushi_A")
    ap.add_argument("--out", default="preview/diagnose"); ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    policy, pre, post, _ = load_policy(args.policy, args.device, te=0.01)
    env = SushiEnv()
    env.home_q = ScriptedExpert(env).home_q()

    # (1) closed loop, same episode for policy and expert, near / mid / far
    report = {}
    for start in ("near", "mid", "far"):
        cfg = EpisodeCfg(speed=SPEEDS["medium"], sushi="nigiri", yaw=0.0, start_dist=START_DIST[start])
        pol = closed_loop(policy, pre, post, env, cfg, args.device)
        exp = expert_trace(env, cfg)
        report[start] = dict(policy=pol[::6], expert=exp[::6])
        print(f"\n=== start={start} ({cfg.start_dist} m upstream) ===")
        print(" t    | expert phase  grip  dist |  policy grip_cmd  dist  tcp_xyz")
        for p, x in zip(pol[::15], exp[::15]):
            print(f"{p['t']:4.1f}  | {x['phase']:9s} {x['grip_cmd']:5.1f} {x['dist_xy']:.3f} | "
                  f"{p['grip_cmd']:6.1f} {p['dist_xy']:.3f} {p['tcp']}")
    (out / "closed_loop.json").write_text(json.dumps(report, indent=1))

    # (2) open loop on training data
    pol_policy, pre2, post2, _ = load_policy(args.policy, args.device)  # plain chunking for chunk prediction
    ol = open_loop(pol_policy, pre2, post2, args.data, args.device)
    (out / "open_loop.json").write_text(json.dumps(ol, indent=1))
    a = np.array([[o["arm_err_deg"], o["grip_err"], o["demo_starts_moving_at_frame"]] for o in ol])
    early = a[:, 2] < 15
    print(f"\nopen-loop on training starts: arm err {a[:,0].mean():.2f} deg, grip err {a[:,1].mean():.2f}")
    print(f"  demos that start moving immediately (<0.5 s): n={early.sum()}  arm err {a[early,0].mean():.2f}")
    print(f"  demos that wait first:                       n={(~early).sum()}  arm err {a[~early,0].mean():.2f}")


if __name__ == "__main__":
    main()

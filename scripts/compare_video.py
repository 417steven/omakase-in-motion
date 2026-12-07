"""Run several policies on the SAME eval episode and tile their overview views into one mp4.

  python scripts/compare_video.py --ep 15 --out media/compare_ep15.mp4
Episode index refers to eval_policy.py's sequence (seed 10000).
"""
import argparse

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from omakase.env import EpisodeCfg, SushiEnv
from omakase.expert import ScriptedExpert
from scripts.eval_policy import load_policy, to_batch

RUNS = [  # label, checkpoint, load kwargs, with_effort
    ("ACT chunk100 (default)", "act_A", dict(), False),
    ("ACT temporal ensemble", "act_A", dict(te=0.01), False),
    ("Diffusion DDIM10", "dp_A", dict(ddim_steps=10), False),
    ("ACT variant B (TE)", "act_B", dict(te=0.01), False),
]


def label(img, text, status):
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
    except OSError:
        f = ImageFont.load_default()
    d.rectangle([0, 0, im.width, 22], fill=(0, 0, 0))
    d.text((6, 3), text, fill=(255, 255, 255), font=f)
    if status:
        col = (60, 200, 90) if status == "SUCCESS" else (230, 70, 60)
        d.text((im.width - 90, 3), status, fill=col, font=f)
    return np.asarray(im)


def rollout(path, kw, with_effort, cfg, device, steps):
    policy, pre, post, _ = load_policy(path, device, **kw)
    env = SushiEnv(); env.home_q = ScriptedExpert(env).home_q()
    obs = env.reset(cfg); policy.reset()
    frames, done_at = [], None
    for t in range(steps):
        if done_at is None:
            with torch.inference_mode():
                a = post(policy.select_action(pre(to_batch(obs, device, with_effort)))).squeeze(0).float().cpu().numpy()
            obs, _ = env.step(a)
            r = env.evaluate()
            if r["placed"] and obs["state"][6] < 20 and t > 60:
                done_at = t
        if t % 2 == 0:
            frames.append(env.render("overview"))
    r = env.evaluate()
    return frames, ("SUCCESS" if r["success"] else "CRUSHED" if r["crushed"] else
                    "DROPPED" if r["dropped"] else "MISSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=12); ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    rng = np.random.default_rng(10_000)
    for _ in range(args.ep + 1):
        cfg = EpisodeCfg.sample(rng)
    cfg.max_steps = 15 * 30
    steps = int(args.seconds * 30)
    print(f"episode {args.ep}: {cfg}")
    tiles = []
    for name, ck, kw, eff in RUNS:
        fr, st = rollout(f"outputs/{ck}/checkpoints/last/pretrained_model", kw, eff, cfg, args.device, steps)
        print(name, st)
        tiles.append([label(f, name, st if i > len(fr) - 45 else "") for i, f in enumerate(fr)])
    n = min(map(len, tiles))
    out = [np.concatenate([np.concatenate([tiles[0][i], tiles[1][i]], 1),
                           np.concatenate([tiles[2][i], tiles[3][i]], 1)], 0) for i in range(n)]
    imageio.mimsave(args.out, out, fps=15)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

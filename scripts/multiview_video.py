"""Record one policy rollout from every camera (overview / front / wrist), one mp4 per view
plus a labelled side-by-side montage.

  python scripts/multiview_video.py outputs/dp_A/checkpoints/last/pretrained_model --ddim-steps 10 --ep 15 --out media/views
"""
import argparse
from pathlib import Path

import imageio
import mujoco
import numpy as np
import torch

from omakase.env import EpisodeCfg, SushiEnv
from omakase.expert import ScriptedExpert
from scripts.compare_video import label
from scripts.eval_policy import load_policy, to_batch

VIEWS = {"overview": "俯視 overview", "front": "前方相機 front", "wrist": "手腕相機 wrist"}
VIEWS_EN = {"overview": "Overview", "front": "Front camera (policy input)", "wrist": "Wrist camera (policy input)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy"); ap.add_argument("--ep", type=int, default=15)
    ap.add_argument("--te", type=float, default=None); ap.add_argument("--ddim-steps", type=int, default=None)
    ap.add_argument("--h", type=int, default=480); ap.add_argument("--w", type=int, default=640)
    ap.add_argument("--seconds", type=float, default=12); ap.add_argument("--out", default="media/views")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(10_000)
    for _ in range(args.ep + 1):
        cfg = EpisodeCfg.sample(rng)
    cfg.max_steps = 15 * 30
    policy, pre, post, _ = load_policy(args.policy, args.device, te=args.te, ddim_steps=args.ddim_steps)
    env = SushiEnv(); env.home_q = ScriptedExpert(env).home_q()
    hi = mujoco.Renderer(env.model, args.h, args.w)
    obs = env.reset(cfg); policy.reset()
    frames = {v: [] for v in VIEWS}
    stopped = False
    for t in range(int(args.seconds * 30)):
        if not stopped:
            with torch.inference_mode():
                a = post(policy.select_action(pre(to_batch(obs, args.device, False)))).squeeze(0).float().cpu().numpy()
            obs, _ = env.step(a)
            r = env.evaluate()
            stopped = r["placed"] and obs["state"][6] < 20 and t > 60
        for v in VIEWS:
            hi.update_scene(env.data, v)
            frames[v].append(hi.render().copy())
    r = env.evaluate()
    print(cfg, "success" if r["success"] else r)
    for v, fr in frames.items():
        imageio.mimsave(out / f"{v}.mp4", fr, fps=30, macro_block_size=8)
    montage = [np.concatenate([label(frames[v][i], VIEWS_EN[v], "") for v in VIEWS], 1)
               for i in range(len(frames["overview"]))]
    imageio.mimsave(out / "all_views.mp4", montage, fps=30, macro_block_size=8)
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()

"""Record one fragile-sushi episode (overview + wrist camera, with a status line).

  python scripts/fragile_video.py --group A --setting "w=18mm" --t 0.1 --seed 50003 --out a.mp4
  python scripts/fragile_video.py --balls results_balls/press_fit.json --group A --setting "w=22mm" --seed 50003 --out a.mp4

Uses the same episode / sushi seeds as eval_fragile.py (eval_balls.py with --balls), so a row of
episodes.csv can be replayed by its group, setting, t, belt_speed and seed.
"""
from __future__ import annotations

import argparse

import imageio
import numpy as np

from omakase.fragile import FAIL_LABELS, FragileParams, FragileSushiEnv
from omakase.grasp import GraspController

import eval_fragile as ev  # noqa: E402  (same folder)


def _font(size):
    import os
    from PIL import ImageFont
    for f in (os.environ.get("FRAGILE_FONT", ""), "C:/Windows/Fonts/msjh.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--setting", required=True)
    ap.add_argument("--t", type=float, default=None, help="tightness (split sushi); not used with --balls")
    ap.add_argument("--speed", type=float, default=0.10)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--F", type=float, nargs="+", default=list(ev.F_SWEEP))
    ap.add_argument("--v", type=float, nargs="+", default=list(ev.V_SWEEP_MM))
    ap.add_argument("--out", required=True)
    ap.add_argument("--balls", default=None, help="ball sushi: material json (press_fit.json), as eval_balls.py")
    args = ap.parse_args()
    if args.balls is None and args.t is None:
        ap.error("--t is required without --balls")
    from PIL import Image, ImageDraw

    Vs = tuple(int(v) if float(v).is_integer() else v for v in args.v)
    if args.balls:
        import eval_balls as eb
        sets = eb.settings(args.group, tuple(args.F), Vs)
    else:
        sets = ev.settings(args.group, tuple(args.F), Vs)
    pad, label, make = next(s for s in sets if s[1] == args.setting)
    H, W = 368, 480          # multiples of 16 for the video encoder
    if args.balls:
        from omakase.balls import BallSushiEnv
        env = BallSushiEnv(pad=pad, mat=eb.load_mat(None if args.balls == "default" else args.balls),
                           render=True, cameras=())
        args.t = 0.5         # only sets the episode's other random draws, as in eval_balls.py
    else:
        env = FragileSushiEnv(pad=pad, render=True, cameras=())
    import mujoco
    env.renderer = mujoco.Renderer(env.model, H, W)
    ctl = GraspController(env, make())
    env.home_q = ctl.home_q()
    cfg = ev.episode_cfg(args.seed, args.speed)
    fp = FragileParams.sample(np.random.default_rng(args.seed + 11), t=args.t)
    env.reset(cfg, fp)
    ctl.reset(np.random.default_rng(args.seed + 23))
    font, fsmall = _font(18), _font(15)
    frames = []
    for k in range(cfg.max_steps):
        env.step(ctl.act())
        if k % 2 == 0:
            img = np.concatenate([env.render("overview", H, W), env.render("wrist", H, W)], 1)
            im = Image.fromarray(img); dr = ImageDraw.Draw(im)
            f = env.pad_forces()
            dr.rectangle([0, 0, 2 * W, 30], fill=(252, 252, 251))
            if args.balls:
                dr.text((10, 5), f"小球壽司  {args.group} {label}  輸送帶 {args.speed:.2f} m/s   階段 {ctl.phase}", fill=(11, 11, 11), font=font)
                dr.text((10, H - 26), f"壓縮 {1000 * env.sushi_comp:4.2f} mm   永久變形 {1000 * env.bonds.width_set():4.2f} / 夾散門檻 "
                        f"{1000 * env.crush_set:3.1f} mm   塊數 {env.n_pieces}   夾力 {f.min():4.2f} N", fill=(255, 255, 255),
                        font=fsmall, stroke_width=2, stroke_fill=(0, 0, 0))
            else:
                dr.text((10, 5), f"{args.group} {label}  t={args.t}  輸送帶 {args.speed:.2f} m/s   階段 {ctl.phase}", fill=(11, 11, 11), font=font)
                dr.text((10, H - 26), f"壽司壓縮 {1000 * env.sushi_comp:4.2f} / 散掉門檻 {1000 * fp.break_comp:4.2f} mm   "
                        f"夾力 {f.min():4.2f} N   軟墊估計 {ctl.pad.force_est:4.2f} N", fill=(255, 255, 255), font=fsmall,
                        stroke_width=2, stroke_fill=(0, 0, 0))
            frames.append(np.asarray(im))
        if ctl.finished:
            break
    r = env.evaluate()
    end = Image.fromarray(frames[-1].copy()); dr = ImageDraw.Draw(end)
    dr.rectangle([0, 0, 2 * W, 30], fill=(252, 252, 251))
    extra = f"   永久變形 {r['perm_set_mm']:.2f} mm   塊數 {r['pieces']}" if args.balls else f"   推動 {r['push_mm']:.1f} mm"
    dr.text((10, 5), f"結果：{FAIL_LABELS[r['fail'] or None]}   最大壓縮 {r['max_comp_mm']:.2f} mm{extra}",
            fill=(11, 11, 11), font=font)
    frames += [np.asarray(end)] * 30
    imageio.mimsave(args.out, frames, fps=15)
    print(args.out, r["fail"] or "success")


if __name__ == "__main__":
    main()

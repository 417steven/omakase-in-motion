"""Short labelled clips of every ball-sushi group on the SAME episode, for slides.

  # 1. a scripted group (A / B / C / oracle), same episode and controller as eval_balls.py
  python scripts/deck_videos.py rule --group C --setting "F=0.5N,v=10mm/s" --F 0.5 --v 10 \
      --seed 50008 --speed 0.15 --out results_balls/videos_deck/raw_C.mp4
  # a policy (D / F / E) is recorded by eval_policy_fragile.py --n 1 --videos 1 (same frame layout)
  # 2. crop overview + wrist, add a zh-TW title and the deformation-only result, write a poster png
  python scripts/deck_videos.py label --raw raw_C.mp4 --result OK --title "C 組 力的規則" --out C.mp4

Raw frames are [overview | front | wrist] at the policy camera size (240 x 320), every 2nd control
step at 15 fps, exactly like eval_policy_fragile.py --videos.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

RESULT_ZH = {"OK": "成功", "": "成功", "dropped": "掉落", "pushed": "推開", "missed": "沒夾到",
             "off_plate": "沒放到盤上", "place_bad": "放不好"}


def _font(size):
    from PIL import ImageFont
    for f in (os.environ.get("FRAGILE_FONT", ""), "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "C:/Windows/Fonts/msjhbd.ttc"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def rule(a):
    import imageio
    from balls_rescore import reclassify
    import eval_balls as eb
    import eval_fragile as ev
    from omakase.balls import BallSushiEnv
    from omakase.fragile import FragileParams, PadSensor
    from omakase.grasp import GraspController

    Vs = tuple(int(v) if float(v).is_integer() else v for v in a.v)
    pad, label, make = next(s for s in eb.settings(a.group, tuple(a.F), Vs) if s[1] == a.setting)
    env = BallSushiEnv(pad=pad, mat=eb.load_mat(a.mat), n=tuple(a.n_balls), timestep=a.timestep,
                       crush_set=a.crush_set / 1000, render=True, **eb.world_kw(a.mat))
    ctl = GraspController(env, make(), pad=PadSensor())
    env.home_q = ctl.home_q()
    cfg = ev.episode_cfg(a.seed, a.speed)
    fp = FragileParams.sample(np.random.default_rng(a.seed + 11), t=0.5)
    env.reset(cfg, fp)
    ctl.reset(np.random.default_rng(a.seed + 23))
    frames = []
    for k in range(cfg.max_steps):
        env.step(ctl.act())
        if k % 2 == 0:
            frames.append(np.concatenate([env.render("overview"), env.render("front"), env.render("wrist")], 1))
        if ctl.finished:
            break
    r = env.evaluate()
    fail = reclassify(r, None, False) or "OK"
    imageio.mimsave(a.out, frames, fps=15)
    json.dump(dict(group=a.group, setting=label, seed=a.seed, speed=a.speed, fail_deform=fail,
                   perm_set_mm=r.get("perm_set_mm"), peak_force_N=r.get("peak_force_N")),
              open(a.out.rsplit(".", 1)[0] + ".json", "w", encoding="utf-8"), ensure_ascii=False)
    print(a.out, fail, f"set {r.get('perm_set_mm', 0):.2f} mm")


def label(a):
    import imageio
    from PIL import Image, ImageDraw

    rd = imageio.get_reader(a.raw)
    raw = [f for f in rd]
    h, w3 = raw[0].shape[:2]
    w = w3 // 3
    S, HEAD = 2, 48                                    # 2x upscale; 1280 x (480 + 48), multiples of 16
    big, small = _font(26), _font(20)
    res = RESULT_ZH.get(a.result, a.result)
    col = (31, 143, 122) if res == "成功" else (217, 87, 59)

    def frame(img, end=False):
        keep = np.concatenate([img[:, :w], img[:, 2 * w:]], 1)
        im = Image.fromarray(keep).resize((2 * w * S, h * S), Image.BICUBIC)
        out = Image.new("RGB", (2 * w * S, h * S + HEAD), (30, 43, 42))
        out.paste(im, (0, HEAD))
        d = ImageDraw.Draw(out)
        d.text((16, 9), a.title, fill=(255, 255, 255), font=big)
        if a.sub:
            d.text((2 * w * S - 16, 13), a.sub, fill=(201, 214, 210), font=small, anchor="ra")
        d.text((12, HEAD + 8), "俯視", fill=(255, 255, 255), font=small, stroke_width=2, stroke_fill=(0, 0, 0))
        d.text((w * S + 12, HEAD + 8), "手腕相機", fill=(255, 255, 255), font=small, stroke_width=2, stroke_fill=(0, 0, 0))
        if end:
            tx = f"結果：{res}" + (f"　{a.note}" if a.note else "")
            bb = d.textbbox((0, 0), tx, font=big)
            bw, bh = bb[2] - bb[0] + 40, bb[3] - bb[1] + 28
            x0, y0 = (2 * w * S - bw) // 2, HEAD + h * S - bh - 24
            d.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], 12, fill=col)
            d.text((x0 + 20, y0 + 10), tx, fill=(255, 255, 255), font=big)
        return np.asarray(out)

    out = [frame(f) for f in raw] + [frame(raw[-1], end=True)] * int(2.5 * 15)
    imageio.mimsave(a.out, out, fps=15, quality=8, macro_block_size=16)
    Image.fromarray(out[int(a.poster * len(raw))]).save(a.out.rsplit(".", 1)[0] + ".png")
    print(a.out, len(out), "frames")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rule")
    r.add_argument("--group", required=True); r.add_argument("--setting", required=True)
    r.add_argument("--F", type=float, nargs="+", default=[0.5]); r.add_argument("--v", type=float, nargs="+", default=[10])
    r.add_argument("--seed", type=int, required=True); r.add_argument("--speed", type=float, default=0.10)
    r.add_argument("--mat", default="results_balls/press_fit_notear.json")
    r.add_argument("--n-balls", type=int, nargs=3, default=[6, 3, 3])
    r.add_argument("--timestep", type=float, default=1 / 9600); r.add_argument("--crush-set", type=float, default=3.0)
    r.add_argument("--out", required=True)
    l = sub.add_parser("label")
    l.add_argument("--raw", required=True); l.add_argument("--result", required=True)
    l.add_argument("--title", required=True); l.add_argument("--sub", default="")
    l.add_argument("--note", default=""); l.add_argument("--poster", type=float, default=0.45)
    l.add_argument("--out", required=True)
    a = ap.parse_args()
    rule(a) if a.cmd == "rule" else label(a)


if __name__ == "__main__":
    main()

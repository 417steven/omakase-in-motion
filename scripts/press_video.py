"""Video of the virtual press test: the ball sushi (left) and its force-compression curve drawn
as it goes, on top of the team's real press test (right). Two steps, because the MuJoCo machine
(server7) has no matplotlib and this Windows machine cannot run MuJoCo:

  # 1. render (needs MuJoCo; no matplotlib): writes <out>_sim.mp4 and <out>_sim.json
  MUJOCO_GL=egl python scripts/press_video.py render --n 10 5 4 --timestep 0.00010416666666666667 \
      --mat results_balls/press_fit.json --out results_balls/n200_dt9600/press_video
  # 2. compose (needs matplotlib + OpenCV; no MuJoCo): writes <out>.mp4 and <out>.png (last frame)
  python scripts/press_video.py compose --out results_balls/n200_dt9600/press_video

Same run as press_balls.py --show (same material, lattice, step and speed), so the curve matches
press_curve.json. Ball colour = how much its bonds are permanently shortened (orange = squashed for good).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

H, W = 480, 640
RICE = np.array([0.97, 0.97, 0.93])
SQUASH = np.array([0.93, 0.42, 0.16])
EPS_FULL = 0.25          # plastic strain drawn as fully orange
HOLD_S = 2.5             # seconds to hold the last frame


# ----------------------------------------------------------------------------- 1. render (MuJoCo)
def render(a):
    from dataclasses import asdict, replace

    import imageio
    import mujoco

    import press_balls as pb
    from omakase.balls import BallMaterial

    mat = BallMaterial()
    j = json.loads(Path(a.mat).read_text(encoding="utf-8"))
    mat = replace(mat, **{k: v for k, v in j.get("material", j).items() if k in asdict(mat)})
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0, 0, 0.011); cam.distance = 0.115; cam.azimuth = a.azimuth; cam.elevation = a.elevation
    fps = 60
    st = dict(r=None, k=0)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    wr = imageio.get_writer(str(out) + "_sim.mp4", fps=fps / a.every, quality=9, macro_block_size=16)
    log = []                                   # one entry per 60 fps frame (the curve), "kept" marks video frames

    def on_frame(phase, delta, f, m, d, bonds):
        st["k"] += 1
        keep = st["k"] % a.every == 0
        log.append([phase, delta, round(f, 5), keep])
        if not keep:
            return
        if st["r"] is None:
            st["r"] = mujoco.Renderer(m, H, W)
            st["geom"] = np.asarray(pb._CACHE[(tuple(a.n), a.timestep, True)][2].geom)   # (lat, m, BallState)
        # colour each ball by the largest permanent shortening among its bonds
        lat = bonds.lat
        eps = np.where(bonds.alive, (lat.L0 - bonds.Lp) / lat.L0, 0.0).clip(0)
        e_ball = np.zeros(lat.N)
        np.maximum.at(e_ball, bonds.i, eps); np.maximum.at(e_ball, bonds.j, eps)
        m.geom_rgba[st["geom"], :3] = RICE + (SQUASH - RICE) * (e_ball / EPS_FULL).clip(0, 1)[:, None]
        st["r"].update_scene(d, cam)
        wr.append_data(st["r"].render())

    res = pb.run_press(mat, tuple(a.n), a.timestep, a.speed, fps=fps, on_frame=on_frame)
    wr.close()
    if not res.get("ok"):
        raise SystemExit("press run blew up (try a smaller --timestep)")
    real = pb.load_real()
    meta = dict(n=a.n, timestep=a.timestep, speed=a.speed, every=a.every, fps=fps, mat=a.mat,
                set_mm=res["set_mm"], broken=int(res["broken"]), pieces=int(res["pieces"]),
                F13=float(np.interp(13, res["delta_mm"], res["force_N"])),
                real=dict(grid_mm=pb.GRID.tolist(), F_mean=real["F"].tolist(), set_mm=real["set_mm"],
                          raw={tr: dict(d=dd.tolist(), F=ff.tolist()) for tr, (dd, ff) in real["raw"].items()}),
                frames=log)
    Path(str(out) + "_sim.json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"wrote {out}_sim.mp4 ({sum(1 for x in log if x[3])} frames) and _sim.json; set {res['set_mm']:.2f} mm, "
          f"broken {res['broken']}, F at 13 mm {meta['F13']:.2f} N")


# ----------------------------------------------------------------------------- 2. compose (matplotlib)
def _font(size):
    from PIL import ImageFont
    for f in (os.environ.get("FRAGILE_FONT", ""), "C:/Windows/Fonts/msjh.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


class Curve:
    """right panel: real trials + mean, the sim curve so far and the current point"""

    def __init__(self, real, title):
        from plot_fragile import INK, SERIES, plt
        self.fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
        for k, (tr, r) in enumerate(sorted(real["raw"].items())):
            ax.plot(r["d"], r["F"], ".", ms=3, color="0.72", label="實測（3 次）" if k == 0 else None)
        ax.plot(real["grid_mm"], real["F_mean"], color=INK, lw=2, label="實測平均")
        ax.axvline(real["set_mm"], color=INK, ls="--", lw=1)
        ax.text(real["set_mm"] - 0.15, 13.6, f"實測殘留 {real['set_mm']:.1f} mm", color=INK, fontsize=8.5,
                ha="right", va="top")
        self.load, = ax.plot([], [], color=SERIES[0], lw=2.2, label="模擬：往下壓")
        self.unload, = ax.plot([], [], color=SERIES[0], lw=1.6, ls=":", label="模擬：放開")
        self.dot, = ax.plot([], [], "o", ms=7, color=SERIES[1], zorder=5)
        self.set_line = ax.axvline(-1, color=SERIES[0], ls="--", lw=1)
        self.set_txt = ax.text(0, 12.6, "", color=SERIES[0], fontsize=8.5, va="top")
        self.status = ax.text(0.02, 0.97, "", transform=ax.transAxes, fontsize=10, va="top", color=INK)
        ax.set_xlim(0, 14); ax.set_ylim(0, 14)
        ax.set_xlabel("壓縮量（mm，從只放圓盤時算起）"); ax.set_ylabel("總力（N）")
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")
        self.fig.tight_layout()
        self.ld, self.lf, self.ud, self.uf = [], [], [], []

    def add(self, phase, delta, f):
        if delta is None:
            return
        (self.ld if phase == "load" else self.ud).append(delta)
        (self.lf if phase == "load" else self.uf).append(f)

    def draw(self, phase, delta, f, set_mm=None):
        self.load.set_data(self.ld, self.lf)
        self.unload.set_data(self.ud, self.uf)
        if delta is not None:
            self.dot.set_data([delta], [f])
        word = {"settle": "放上去，等它靜止", "load": "往下壓", "unload": "放開（圓盤往上收）", "end": "結束"}[phase]
        d_txt = "—" if delta is None else f"{delta:.1f} mm"
        self.status.set_text(f"{word}\n壓縮 {d_txt}　力 {f:.2f} N")
        if set_mm is not None:
            self.set_line.set_xdata([set_mm, set_mm])
            self.set_txt.set_position((set_mm + 0.15, 12.6))
            self.set_txt.set_text(f"模擬殘留 {set_mm:.1f} mm")
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()


def compose(a):
    import cv2
    from PIL import Image, ImageDraw

    meta = json.loads(Path(a.out + "_sim.json").read_text(encoding="utf-8"))
    n, ts, speed = meta["n"], meta["timestep"], meta["speed"]
    nb = n[0] * n[1] * n[2]
    curve = Curve(meta["real"], f"{nb} 顆小球壽司 vs 實測壓縮曲線")
    font, fsmall = _font(20), _font(15)

    def left_with_text(rgb):
        im = Image.fromarray(rgb).convert("RGBA")
        box = Image.new("RGBA", im.size, (0, 0, 0, 0)); bd = ImageDraw.Draw(box)
        bd.rectangle((0, 0, W, 62), fill=(252, 252, 251, 225))          # the sky renders black
        bd.rectangle((0, H - 36, W, H), fill=(252, 252, 251, 200))
        im = Image.alpha_composite(im, box).convert("RGB"); dr = ImageDraw.Draw(im)
        dr.text((12, 8), f"{nb} 顆小球（{n[0]}×{n[1]}×{n[2]}），步長 1/{round(1 / ts)} 秒", font=font, fill=(20, 20, 20))
        dr.text((12, 36), f"壓速 {1000 * speed:g} mm/s（實測約 0.8 mm/s；模型跟速度無關）", font=fsmall, fill=(70, 70, 70))
        dr.text((12, H - 28), "顏色：越橘 = 永久壓扁越多　藍色板 = 8.7 g 圓盤", font=fsmall, fill=(70, 70, 70))
        return np.asarray(im)

    cap = cv2.VideoCapture(a.out + "_sim.mp4")
    fps = meta["fps"] / meta["every"]
    wr = cv2.VideoWriter(a.out + ".mp4", cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"avc1"), fps, (2 * W, H))
    if not wr.isOpened():
        raise SystemExit("cannot open an H.264 writer (Windows Media Foundation)")
    last, k = None, 0
    for phase, delta, f, keep in meta["frames"]:
        curve.add(phase, delta, f)
        if not keep:
            continue
        ok, bgr = cap.read()
        if not ok:
            break
        left = left_with_text(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        last = (left, phase, delta, f)
        frame = np.concatenate([left, curve.draw(phase, delta, f)], 1)
        wr.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)); k += 1
    left, phase, delta, f = last
    end = np.concatenate([left, curve.draw("end", delta, f, meta["set_mm"])], 1)
    for _ in range(int(HOLD_S * fps)):
        wr.write(cv2.cvtColor(end, cv2.COLOR_RGB2BGR))
    wr.release()
    Image.fromarray(end).save(a.out + ".png")
    print(f"wrote {a.out}.mp4 ({k} frames + {HOLD_S:g} s hold) and {a.out}.png; sim set {meta['set_mm']:.2f} mm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("render", "compose"))
    ap.add_argument("--out", required=True, help="path without extension")
    ap.add_argument("--n", type=int, nargs=3, default=[10, 5, 4])
    ap.add_argument("--timestep", type=float, default=1 / 9600)
    ap.add_argument("--speed", type=float, default=0.002)
    ap.add_argument("--mat", default="results_balls/press_fit.json")
    ap.add_argument("--every", type=int, default=2, help="keep every k-th 60 fps frame (2 = real time at 30 fps)")
    ap.add_argument("--azimuth", type=float, default=65)
    ap.add_argument("--elevation", type=float, default=-14)
    a = ap.parse_args()
    render(a) if a.step == "render" else compose(a)


if __name__ == "__main__":
    main()

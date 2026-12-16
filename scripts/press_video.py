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
def bonds_n_balls(a):
    from omakase.balls import BallLattice
    return BallLattice(grade=a.key[1:] if a.key[0] == "g" else a.key).N if isinstance(a.key[0], str) else int(np.prod(a.n))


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
            st["geom"] = np.asarray(next(v for k, v in pb._CACHE.items() if k[2] is True)[2].geom)   # (lat, m, BallState)
        # colour each ball by the largest permanent shortening among its bonds
        lat = bonds.lat
        eps = np.where(bonds.alive, (lat.L0 - bonds.Lp) / lat.L0, 0.0).clip(0)
        e_ball = np.zeros(lat.N)
        np.maximum.at(e_ball, bonds.i, eps); np.maximum.at(e_ball, bonds.j, eps)
        m.geom_rgba[st["geom"], :3] = RICE + (SQUASH - RICE) * (e_ball / EPS_FULL).clip(0, 1)[:, None]
        st["r"].update_scene(d, cam)
        wr.append_data(st["r"].render())

    res = pb.run_press(mat, a.key, a.timestep, a.speed, fps=fps, on_frame=on_frame, free_s=a.free,
                       test=a.test)
    wr.close()
    if not res.get("ok"):
        raise SystemExit("press run blew up (try a smaller --timestep)")
    real = pb.load_real(test=a.test)
    meta = dict(n=a.n, grade=a.grade, nigiri=a.nigiri, balls=int(len(st['geom'])) if st.get('geom') is not None else int(bonds_n_balls(a)), timestep=a.timestep, speed=a.speed, every=a.every, fps=fps, mat=a.mat,
                test=a.test, tool_label=pb.TESTS[a.test]["label"], d_max_mm=1000 * pb.TESTS[a.test]["d_max"],
                set_mm=res["set_mm"], free_set_mm=res.get("free_set_mm"), broken=int(res["broken"]),
                pieces=int(res["pieces"]),
                F13=float(np.interp(13, res["delta_mm"], res["force_N"])),
                real=dict(grid_mm=real["grid"].tolist(), F_mean=real["F"].tolist(), set_mm=real["set_mm"],
                          raw={tr: dict(d=dd.tolist(), F=ff.tolist()) for tr, (dd, ff) in real["raw"].items()}),
                frames=log)
    Path(str(out) + "_sim.json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"wrote {out}_sim.mp4 ({sum(1 for x in log if x[3])} frames) and _sim.json; set {res['set_mm']:.2f} mm, "
          f"broken {res['broken']}, F at 13 mm {meta['F13']:.2f} N, free set {res.get('free_set_mm')}")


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
        ax.set_xlim(0, max(14, real.get("xmax", 14))); ax.set_ylim(0, 14)
        ax.set_xlabel(f"壓縮量（mm，從只放{real.get('tool', '圓盤')}時算起）"); ax.set_ylabel("總力（N）")
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")
        self.fig.tight_layout()
        self.ld, self.lf, self.ud, self.uf = [], [], [], []

    def add(self, phase, delta, f):
        if delta is None or phase == "free":
            return
        (self.ld if phase == "load" else self.ud).append(delta)
        (self.lf if phase == "load" else self.uf).append(f)

    def draw(self, phase, delta, f, set_mm=None, free_mm=None):
        self.load.set_data(self.ld, self.lf)
        self.unload.set_data(self.ud, self.uf)
        if delta is not None:
            self.dot.set_data([delta], [f])
        word = {"settle": "放上去，等它靜止", "load": "往下壓", "unload": "放開（壓頭往上收）",
                "free": "壓頭完全移開，看它還會不會彈回", "end": "結束"}[phase]
        d_txt = "—" if delta is None else f"{delta:.1f} mm"
        if phase == "free" or (phase == "end" and free_mm is not None):
            self.status.set_text(f"{word}\n壽司比壓之前矮 {delta:.1f} mm")
        else:
            self.status.set_text(f"{word}\n壓縮 {d_txt}　力 {f:.2f} N")
        if set_mm is not None:
            self.set_line.set_xdata([set_mm, set_mm])
            self.set_txt.set_position((set_mm + 0.15, 12.6))
            self.set_txt.set_text(f"模擬殘留 {set_mm:.1f} mm" +
                                  (f"\n（移開後 {free_mm:.1f} mm）" if free_mm is not None else ""))
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()


def compose(a):
    import cv2
    from PIL import Image, ImageDraw

    meta = json.loads(Path(a.out + "_sim.json").read_text(encoding="utf-8"))
    n, ts, speed = meta["n"], meta["timestep"], meta["speed"]
    nb = meta.get("balls") or n[0] * n[1] * n[2]
    grade = meta.get("grade")
    curve = Curve(dict(meta["real"], xmax=meta.get("d_max_mm", 13) + 1, tool=meta.get("tool_label", "8.7 g 圓盤")), a.label or f"{nb} 顆小球壽司 vs 實測壓縮曲線")
    font, fsmall = _font(20), _font(15)

    def left_with_text(rgb):
        im = Image.fromarray(rgb).convert("RGBA")
        box = Image.new("RGBA", im.size, (0, 0, 0, 0)); bd = ImageDraw.Draw(box)
        bd.rectangle((0, 0, W, 62), fill=(252, 252, 251, 225))          # the sky renders black
        bd.rectangle((0, H - 36, W, H), fill=(252, 252, 251, 200))
        im = Image.alpha_composite(im, box).convert("RGB"); dr = ImageDraw.Draw(im)
        ng = meta.get("nigiri")
        if ng:
            from omakase.ball_lattice import BallLattice
            xc = BallLattice(grade=("nigiri", *ng[:4], int(ng[4]), *ng[5:])).cells[0] * 1e3
            band = float(xc[xc < ng[0] * 1.1].sum())
        shape = (f"握壽司外形，中段 {band:.0f} mm 用 {ng[0]:g} mm 小球{'、球間碰撞' if ng[4] else ''}" if ng else
                 f"局部加密 {grade[0]:g}–{grade[1]:g} mm" if grade else f"{n[0]}×{n[1]}×{n[2]}")
        dr.text((12, 8), f"{nb} 顆小球（{shape}），步長 1/{round(1 / ts)} 秒", font=font, fill=(20, 20, 20))
        dr.text((12, 36), a.note or f"壓速 {1000 * speed:g} mm/s（實測約 {'1.2' if str(meta.get('test', '')).startswith('tool') else '0.8'} mm/s；模型跟速度無關）", font=fsmall,
                fill=(70, 70, 70))
        dr.text((12, H - 28), f"顏色：越橘 = 永久壓扁越多　藍色板 = {meta.get('tool_label', '8.7 g 圓盤')}", font=fsmall, fill=(70, 70, 70))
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
    end = np.concatenate([left, curve.draw("end", delta, f, meta["set_mm"], meta.get("free_set_mm"))], 1)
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
    ap.add_argument("--grade", type=float, nargs=4, default=None, metavar=("FINE_MM", "COARSE_MM", "BAND_MM", "NZ"),
                    help="locally refined lattice instead of --n (as press_balls.py --grade)")
    ap.add_argument("--nigiri", type=float, nargs="+", default=None, help="as press_balls.py --nigiri")
    ap.add_argument("--timestep", type=float, default=1 / 9600)
    ap.add_argument("--speed", type=float, default=0.002)
    ap.add_argument("--mat", default="results_balls/press_fit.json")
    ap.add_argument("--free", type=float, default=2.0,
                    help="render: seconds the sushi is left alone after the disk has gone up (0 = stop at the set)")
    ap.add_argument("--label", default=None, help="compose: title over the curve (default: N balls vs the real test)")
    ap.add_argument("--note", default=None, help="compose: second line over the sushi (default: the press speed)")
    ap.add_argument("--every", type=int, default=2, help="keep every k-th 60 fps frame (2 = real time at 30 fps)")
    ap.add_argument("--test", default="disk", choices=tuple(["disk", "tool", "tool29"]), help="render: which press test (press_balls.TESTS)")
    ap.add_argument("--azimuth", type=float, default=65)
    ap.add_argument("--elevation", type=float, default=-14)
    a = ap.parse_args()
    a.key = (("nigiri", *a.nigiri[:4], int(a.nigiri[4]), *a.nigiri[5:]) if a.nigiri else
             ("g", *a.grade[:3], int(a.grade[3])) if a.grade else tuple(a.n))
    render(a) if a.step == "render" else compose(a)


if __name__ == "__main__":
    main()

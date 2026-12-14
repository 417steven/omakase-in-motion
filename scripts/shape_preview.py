"""Shaded 3D previews of nigiri ball lattices (numpy + PIL painter's algorithm; no MuJoCo), 2026-12-09.
python scripts/shape_preview.py --out results_balls/shape/loaf_compare.png"""
import argparse, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omakase.ball_lattice import BallLattice

SIDE = [3.0, 3.0, 3.5, 3.75]


def sprite(rad, rgb):
    n = 2 * rad + 1
    y, x = np.mgrid[-rad:rad + 1, -rad:rad + 1] / max(rad, 1)
    r2 = x * x + y * y
    z = np.sqrt(np.clip(1 - r2, 0, 1))
    light = np.array([-0.45, -0.55, 0.70]); light /= np.linalg.norm(light)
    lam = np.clip(x * light[0] + y * light[1] + z * light[2], 0, 1)
    shade = 0.35 + 0.65 * lam
    img = np.zeros((n, n, 4), np.uint8)
    img[..., :3] = np.clip(np.array(rgb)[None, None] * shade[..., None], 0, 255)
    img[..., 3] = np.where(r2 <= 1, 255, 0)
    edge = (r2 > 0.86) & (r2 <= 1)
    img[edge, :3] = (img[edge, :3] * 0.55).astype(np.uint8)
    return Image.fromarray(img, "RGBA")


def render(lat, size=(620, 360), scale=8.5, az=-38, el=28):
    P = lat.pos * 1e3; R = lat.radii * 1e3
    a, e = np.radians(az), np.radians(el)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Q = P @ Rz.T
    # camera looks along +y after yaw, tilted down by el
    u = Q[:, 0]
    v = Q[:, 2] * np.cos(e) + Q[:, 1] * np.sin(e)          # screen up
    depth = Q[:, 1] * np.cos(e) - Q[:, 2] * np.sin(e)      # away from the camera (front-above)
    img = Image.new("RGBA", size, (245, 245, 242, 255))
    cx, cy = size[0] / 2, size[1] * 0.58
    cache = {}
    for i in np.argsort(-depth):
        rad = max(2, int(round(R[i] * scale)))
        t = (R[i] - 1.2) / 0.6
        rgb = (250 - 40 * t, 246 - 60 * t, 236 - 110 * t)       # rice white -> warm for big balls
        key = (rad, tuple(int(c) for c in rgb))
        if key not in cache:
            cache[key] = sprite(rad, key[1])
        img.alpha_composite(cache[key], (int(cx + u[i] * scale - rad), int(cy - v[i] * scale - rad)))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cases = [("目前版本（超橢球 3）", dict(grade=("nigiri", 2.5, 4, 20, 3, 1, 0, 1.2, 0, *SIDE)))]
    for q, p, name in [(2.0, 2.5, "A 圓頂"), (2.5, 2.5, "B 麵包形"), (2.5, 4.0, "C 麵包形、俯視較方"), (3.0, 4.0, "D 較方")]:
        cases.append((f"{name}（q {q:g}, p {p:g}）", dict(grade=("nigiri", 2.5, 4, 20, -q, 1, 0, 1.2, 0, *SIDE), plan=p)))
    font = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 22)
    tiles = []
    for title, kw in cases:
        lat = BallLattice(**kw)
        im = render(lat)
        d = ImageDraw.Draw(im)
        d.text((14, 10), f"{title}：{lat.N} 顆", fill=(30, 30, 30), font=font)
        tiles.append(im)
    W, H = tiles[0].size
    sheet = Image.new("RGB", (2 * W, 3 * H), (255, 255, 255))
    for k, t in enumerate(tiles):
        sheet.paste(t.convert("RGB"), ((k % 2) * W, (k // 2) * H))
    d = ImageDraw.Draw(sheet)
    d.text((W + 20, 2 * H + 40), "外框都是實測 51.7 × 25 × 24 mm\n中段 2.5 mm 小球，兩端 3.0 3.0 3.5 3.75 mm\nA–D：最外層的球貼齊平滑曲面\nq 越小頂部越圓；p 越小俯視越像橢圓",
           fill=(40, 40, 40), font=font, spacing=10)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

"""Render the omakase sim Cello at a recorded real pose (or a given sim pose).

Run with the sim environment:
    ..\\cello-sushi-sim\\.venv\\Scripts\\python.exe render_pose.py poses\\zero.json
    ..\\cello-sushi-sim\\.venv\\Scripts\\python.exe render_pose.py --sim 0 0 0 0 0 0 0 --out ref.png
    ..\\cello-sushi-sim\\.venv\\Scripts\\python.exe render_pose.py --reference      # sign reference sheet
Writes a PNG with front-left / side / top / sim-wrist views (+ the real gripper photo if recorded).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str((HERE.parent if (HERE.parent / "omakase").is_dir() else HERE.parent / "omakase-in-motion")))
sys.path.insert(0, str(HERE))

from omakase.scene import SceneCfg, build_xml  # noqa: E402
import mapping  # noqa: E402

GRIP_TRAVEL = mapping.GRIP_TRAVEL
W, H = 400, 300
# free cameras around the arm: (azimuth, elevation, distance), lookat ~ mid-arm
VIEWS = {"front-left": (225, -20, 0.95), "side (+y)": (270, -5, 0.95), "top": (180, -89, 1.0)}


class Renderer:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_string(build_xml(SceneCfg()))
        self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, H, W)
        self.qadr = [self.m.joint(f"joint{i}").qposadr[0] for i in range(1, 7)]
        self.gl = self.m.joint("joint7_left").qposadr[0]
        self.gr = self.m.joint("joint7_right").qposadr[0]
        self.tcp = self.m.site("tcp").id
        # park the sushi/plates out of the way so they do not hide the arm
        self.d.qpos[self.m.joint("sushi_free").qposadr[0]:][:3] = (0.3, 0.6, 0.05)

    def set(self, sim7):
        self.d.qpos[self.qadr] = np.deg2rad(sim7[:6])
        q = -GRIP_TRAVEL * np.clip(sim7[6], 0, 100) / 100
        self.d.qpos[self.gl] = self.d.qpos[self.gr] = q
        mujoco.mj_forward(self.m, self.d)
        return self.d.site_xpos[self.tcp].copy()

    def view(self, name):
        if name == "wrist":
            self.r.update_scene(self.d, "wrist")
        else:
            cam = mujoco.MjvCamera()
            cam.azimuth, cam.elevation, cam.distance = VIEWS[name]
            # frame base-to-gripper: look at the midpoint, back off for a long reach
            tcp = self.d.site_xpos[self.tcp]
            mid = (np.array([0.0, 0.0, 0.15]) + tcp) / 2
            cam.lookat[:] = mid
            cam.distance = max(cam.distance, 1.6 * np.linalg.norm(tcp - [0, 0, 0.15]) + 0.4)
            self.r.update_scene(self.d, cam)
        return Image.fromarray(self.r.render())


def labelled(img, text):
    img = img.resize((W, H))
    ImageDraw.Draw(img).rectangle((0, 0, W, 18), fill=(0, 0, 0))
    ImageDraw.Draw(img).text((4, 3), text, fill=(255, 255, 255))
    return img


def sheet(tiles, cols):
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (cols * W, rows * H), (40, 40, 40))
    for k, t in enumerate(tiles):
        out.paste(t, ((k % cols) * W, (k // cols) * H))
    return out


def render_pose(rd, sim7, title, photo=None):
    tcp = rd.set(sim7)
    tiles = [labelled(rd.view(v), f"sim {v}") for v in VIEWS] + [labelled(rd.view("wrist"), "sim wrist cam")]
    if photo is not None:
        tiles.append(labelled(Image.open(photo).convert("RGB"), "REAL gripper cam"))
    img = sheet(tiles, 3)
    head = Image.new("RGB", (img.width, 40), (0, 0, 0))
    d = ImageDraw.Draw(head)
    d.text((6, 4), title, fill=(255, 255, 0))
    d.text((6, 22), "sim Motor_0..5 deg = " + ", ".join(f"{v:.1f}" for v in sim7[:6])
           + f" | gripper {sim7[6]:.0f} | tcp xyz = " + ", ".join(f"{v:.3f}" for v in tcp), fill=(255, 255, 255))
    full = Image.new("RGB", (img.width, img.height + 40))
    full.paste(head, (0, 0))
    full.paste(img, (0, 40))
    return full, tcp


def reference(rd, out_dir):
    """Zero pose and each joint at +30 deg (gripper half closed in the last tile)."""
    out_dir.mkdir(exist_ok=True)
    base = [0, 0, 0, 0, 0, 0, 0]
    poses = [("zero (all 0, gripper open)", base)]
    for j in range(6):
        p = list(base)
        p[j] = 30
        poses.append((f"Motor_{j} = +30 deg", p))
    poses.append(("gripper = 100 (closed)", base[:6] + [100]))
    tiles = []
    for title, p in poses:
        rd.set(p)
        tiles.append(labelled(rd.view("front-left"), title))
    sheet(tiles, 4).save(out_dir / "reference_front-left.png")
    tiles = []
    for title, p in poses:
        rd.set(p)
        tiles.append(labelled(rd.view("side (+y)"), title))
    sheet(tiles, 4).save(out_dir / "reference_side.png")
    print("saved", out_dir / "reference_front-left.png", "and reference_side.png")


def camera_refs(rd, sim7, out_dir, tag):
    """Full-size (640x480) sim views from the policy cameras, for live alignment overlays."""
    out_dir.mkdir(exist_ok=True)
    rd.set(sim7)
    big = mujoco.Renderer(rd.m, 480, 640)
    for cam in ("front", "wrist"):
        big.update_scene(rd.d, cam)
        path = out_dir / f"camref_{cam}_{tag}.png"
        Image.fromarray(big.render()).save(path)
        print("saved", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pose", nargs="?", help="pose JSON from read_pose.py")
    ap.add_argument("--camref", action="store_true", help="write 640x480 front/wrist camera views for camera_align.py")
    ap.add_argument("--sim", nargs=7, type=float, help="render a sim pose directly (6 deg + gripper 0..100)")
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    rd = Renderer()

    if args.reference:
        reference(rd, HERE / "renders")
        return
    if args.camref:
        if args.sim:
            camera_refs(rd, args.sim, HERE / "renders", "sim")
        else:
            rec = json.loads(Path(args.pose).read_text(encoding="utf-8"))
            camera_refs(rd, mapping.real_to_sim(rec["angle_deg"], mapping.load()), HERE / "renders", rec["name"])
        return
    if args.sim:
        img, _ = render_pose(rd, args.sim, "sim pose")
        out = Path(args.out or HERE / "renders" / "sim_pose.png")
    else:
        rec = json.loads(Path(args.pose).read_text(encoding="utf-8"))
        m = mapping.load()
        sim7 = mapping.real_to_sim(rec["angle_deg"], m)
        photo = Path(args.pose).parent / rec["wrist_image"] if rec.get("wrist_image") else None
        title = (f"pose '{rec['name']}'  real deg = " + ", ".join(f"{v:.1f}" for v in rec["angle_deg"])
                 + f"   mapping: {m['source']}")
        img, _ = render_pose(rd, sim7, title, photo)
        out = Path(args.out or HERE / "renders" / f"{rec['name']}.png")
    out.parent.mkdir(exist_ok=True)
    img.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()

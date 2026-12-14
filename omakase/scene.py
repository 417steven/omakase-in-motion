"""Build the MuJoCo scene: StarAI Cello + sushi conveyor (kaiten) + cameras.

World frame: table top is z=0, Cello base at origin, +x points from the arm towards
the conveyor. The near straight segment of the conveyor is parallel to y; plates move
in +y there ("downstream" = +y, "upstream" = -y).

All lengths in metres.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import mujoco

# absolute(), not resolve(): on Windows resolve() turns a mapped drive (Z:) into a UNC path
# that MuJoCo's mesh loader cannot open.
ASSETS = Path(__file__).absolute().parent.parent / "assets"
CELLO_DIR = ASSETS / "cello"


@dataclass
class TrackCfg:
    # Conveyor geometry. Everything is a parameter so it can be replaced by measured numbers.
    #   shape="straight": one straight belt, `length` x `width`, running +y in front of the arm
    #                     (default since 2026-11-23: 70 cm x 10 cm)
    #   shape="stadium" : the original kaiten loop (two straights + two semicircles, use n_plates=8)
    shape: str = "straight"
    near_x: float = 0.30          # x of the (near) belt centreline = pick zone
    length: float = 0.70          # straight belt length
    width: float = 0.10           # straight belt width
    straight_len: float = 0.20    # stadium only: length of each straight
    radius: float = 0.075         # stadium only: radius of the two semicircles (centreline)
    height: float = 0.045         # top surface of the belt above table
    n_plates: int = 3
    plate_radius: float = 0.03    # 6 cm plates


@dataclass
class SceneCfg:
    track: TrackCfg = field(default_factory=TrackCfg)
    place_xy: tuple[float, float] = (0.10, 0.24)  # drop-off plate (放置盤)
    img_h: int = 240
    img_w: int = 320
    timestep: float = 0.002
    # ---- fragile-sushi extensions (see omakase/fragile.py). Defaults rebuild the original scene.
    # sushi_model "rigid": rice + neta boxes (nigiri / tamago, crush judged by force)
    #             "split": rice-only sushi made of two halves joined by a spring along its width,
    #                      so squeezing really compresses it (plan W2, simple version)
    sushi_model: str = "rigid"
    # pad "soft"  : original 22x20x8 mm fingertip pads with soft contact
    #     "rigid" : hard fingertips, same gripping-surface position (plan group A: no pad)
    #     "spring": compliant pad on a slide joint, compression readable (plan W3, groups B-F)
    pad: str = "soft"
    pad_size: tuple = (0.010, 0.020, 0.005)   # m: face width (along sushi length), height (along finger), thickness
    grip_kp: float = 400.0        # gripper servo stiffness, N/m per finger. GUESS - measure on the real gripper
    grip_kv: float = 4.0
    grip_force: float = 6.0       # N, gripper force limit
    contact_timeconst: float = 0.004   # solref timeconst of pad/sushi contacts in fragile scenes
    # sushi_model "balls" (omakase/balls.py): lattice of balls with elastoplastic bonds
    ball_n: tuple = (6, 3, 3)
    ball_dims: tuple = (0.0517, 0.025, 0.024)   # m, measured sushi (press test 2026-12-07)
    ball_grade: tuple | None = None             # (fine_mm, coarse_mm, band_mm, nz): locally refined lattice


# --------------------------------------------------------------------------- robot

def _robot_xml() -> ET.Element:
    """Convert the official URDF once, return its <mujoco> root."""
    out = CELLO_DIR / "cello_converted.xml"
    if not out.exists():
        src = (CELLO_DIR / "cello.urdf").read_text()
        src = src.replace("package://cello_description/meshes/", "")
        src = re.sub(r'<link name="world"/>', "", src)
        src = re.sub(r'<joint name="world_to_base".*?</joint>', "", src, flags=re.S)
        src = src.replace(
            '<robot\n  name="cello_description">',
            '<robot name="cello_description">\n<mujoco><compiler meshdir="meshes" '
            'balanceinertia="true" discardvisual="true" fusestatic="false"/></mujoco>', 1)
        tmp = CELLO_DIR / "cello_mj.urdf"
        tmp.write_text(src)
        m = mujoco.MjModel.from_xml_path(str(tmp))
        mujoco.mj_saveLastXML(str(out), m)
    return ET.parse(out).getroot()


def _sub(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})


def _fmt(*v):
    return " ".join(f"{x:.6g}" for x in v)


def build_xml(cfg: SceneCfg | None = None) -> str:
    cfg = cfg or SceneCfg()
    t = cfg.track
    robot = _robot_xml()

    root = ET.Element("mujoco", model="omakase_in_motion")
    _sub(root, "compiler", angle="radian", meshdir=str(CELLO_DIR / "meshes"), autolimits="true")
    _sub(root, "option", timestep=cfg.timestep, integrator="implicitfast", cone="elliptic",
         impratio="10", noslip_iterations="3")
    vis = _sub(root, "visual")
    _sub(vis, "global", offwidth=1280, offheight=960)
    _sub(vis, "quality", shadowsize=4096)
    _sub(vis, "headlight", ambient="0.25 0.25 0.25", diffuse="0.3 0.3 0.3", specular="0 0 0")

    default = _sub(root, "default")
    _sub(default, "geom", solref="0.004 1", solimp="0.95 0.99 0.001")
    d_vis = _sub(default, "default", **{"class": "visual"})
    _sub(d_vis, "geom", contype=0, conaffinity=0, group=2)
    d_col = _sub(default, "default", **{"class": "pad"})
    if cfg.pad == "soft":
        # soft-ish fingertip pads so penetration ~ squeeze, high friction like rubber tips
        _sub(d_col, "geom", type="box", friction="1.5 0.02 0.001", solref="0.006 1",
             solimp="0.9 0.98 0.002", rgba="0.15 0.15 0.15 1", group=3, condim=4)
    else:
        # fragile scenes: stiff contact (compression should happen in the sushi / pad joints, not
        # in contact penetration); low friction so the sushi's per-episode mu decides
        # (MuJoCo takes the max of the two geoms' friction)
        _sub(d_col, "geom", type="box", friction="0.1 0.02 0.001", solref=f"{cfg.contact_timeconst:g} 1",
             solimp="0.95 0.99 0.0005", rgba="0.15 0.15 0.15 1", group=3, condim=4)

    asset = _sub(root, "asset")
    for mesh in robot.find("asset"):
        asset.append(mesh)
    _sub(asset, "texture", name="grid", type="2d", builtin="checker", rgb1=".72 .62 .48",
         rgb2=".68 .58 .45", width=512, height=512)
    _sub(asset, "material", name="table", texture="grid", texrepeat="8 8", reflectance="0.05")
    _sub(asset, "material", name="belt", rgba="0.18 0.25 0.55 1")
    _sub(asset, "material", name="plate", rgba="0.96 0.96 0.94 1")
    _sub(asset, "material", name="arm", rgba="0.85 0.86 0.9 1")
    _sub(asset, "material", name="arm_dark", rgba="0.2 0.2 0.22 1")
    # extra textures for domain randomization v2 (swapped onto materials at reset; unused otherwise)
    _sub(asset, "texture", name="dr_noise", type="2d", builtin="flat", mark="random", random="0.3",
         rgb1=".85 .85 .85", rgb2=".85 .85 .85", markrgb=".35 .35 .35", width=256, height=256)
    _sub(asset, "texture", name="dr_check", type="2d", builtin="checker", rgb1=".95 .95 .95",
         rgb2=".45 .45 .45", width=256, height=256)
    _sub(asset, "texture", name="dr_grad", type="2d", builtin="gradient", rgb1="1 1 1",
         rgb2=".35 .35 .35", width=256, height=256)
    _sub(asset, "material", name="distractor", rgba="0.6 0.6 0.6 1")

    wb = _sub(root, "worldbody")
    _sub(wb, "light", pos="0.3 -0.5 1.5", dir="0 0.3 -1", diffuse="0.55 0.55 0.55", castshadow="true")
    _sub(wb, "light", pos="-0.4 0.6 1.2", dir="0.3 -0.4 -1", diffuse="0.3 0.3 0.3", castshadow="false")
    _sub(wb, "light", name="dr_light", pos="0.6 0.4 1.0", dir="-0.4 -0.3 -1", diffuse="0.4 0.4 0.4",
         castshadow="true", active="false")
    # distractor objects for domain randomization v2: mocap (no physics), parked under the table
    for i in range(6):
        db = _sub(wb, "body", name=f"distractor{i}", mocap="true", pos=_fmt(0, 0, -1 - i * 0.1))
        kind = ("box", "cylinder", "sphere", "box", "cylinder", "capsule")[i]
        size = {"box": "0.03 0.02 0.025", "cylinder": "0.025 0.03", "sphere": "0.025",
                "capsule": "0.015 0.03"}[kind]
        _sub(db, "geom", name=f"distractor{i}", type=kind, size=size, material="distractor",
             contype=0, conaffinity=0)
    _sub(wb, "geom", name="table", type="box", pos="0.15 0 -0.02", size="0.6 0.6 0.02",
         material="table", friction="0.8 0.01 0.001")
    _sub(wb, "geom", name="floor", type="plane", pos="0 0 -0.75", size="3 3 0.1", rgba=".4 .4 .42 1",
         contype=0, conaffinity=0)

    # ---- robot: copy converted bodies, make meshes visual only, add pads/site/camera
    rb = robot.find("worldbody/body")
    for g in rb.iter("geom"):
        g.set("class", "visual")
        for k in ("rgba",):
            g.attrib.pop(k, None)
        g.set("material", "arm_dark" if g.get("mesh") in ("base_link", "link7_left", "link7_right") else "arm")
    for j in rb.iter("joint"):
        j.attrib.pop("actuatorfrcrange", None)
        if j.get("name").startswith("joint7"):
            j.set("damping", "2.0"); j.set("armature", "0.002")
        else:
            j.set("damping", "0.6"); j.set("armature", "0.02"); j.set("frictionloss", "0.02")
    for b in rb.iter("body"):
        b.set("gravcomp", "1")   # hobby servos hold pose well; keep tracking error small
    base = _sub(wb, "body", name="cello", pos="0 0 0")
    base.append(rb)

    def body(name):
        return next(b for b in rb.iter("body") if b.get("name") == name)

    l6 = body("link6")
    # gripper approach direction is +z of link6; fingers close along world y at zero pose
    _sub(l6, "site", name="tcp", pos="0 0.0137 0.008", size="0.004", rgba="1 0 0 0.6", group=4)
    _sub(l6, "camera", name="wrist", pos="0 -0.045 -0.07", xyaxes="1 0 0 0 -0.96 0.29",
         fovy="75")
    # palm: stop objects passing through the gripper body
    _sub(l6, "geom", name="palm", type="box", pos="0 0.0137 -0.034", size="0.03 0.018 0.006",
         rgba="0.2 0.2 0.2 0.0", group=3)
    for side, sgn in (("left", 1), ("right", -1)):
        lk = body(f"link7_{side}")
        # inner face of finger at z = +-0.0266 (link7 frame); fingertip at y=+0.018; pad = last 2 cm
        if cfg.pad == "soft":
            zc = sgn * (0.0266 + 0.004)
            _sub(lk, "geom", name=f"pad_{side}", pos=_fmt(0, 0.008, zc), size="0.011 0.010 0.004",
                 **{"class": "pad"})
            continue
        # fragile scenes: the gripping surface stays at z = +-0.0266 (same opening as the original);
        # the pad extends outwards from it, so pressing pushes it along +sgn*z (= compression)
        pw, ph, pt = cfg.pad_size
        pos = _fmt(0, 0.018 - ph / 2, sgn * (0.0266 + pt / 2))
        size = _fmt(pw / 2, ph / 2, pt / 2)
        if cfg.pad == "rigid":
            _sub(lk, "geom", name=f"pad_{side}", pos=pos, size=size, **{"class": "pad"})
        else:   # spring pad: stiffness / damping are set per episode by the env
            pb = _sub(lk, "body", name=f"padbody_{side}", pos=pos)
            # armature makes the pad's end stop (a fully squashed sponge) stiff; pad dynamics stay
            # fast enough (~14 Hz, damped) for closing speeds of a few mm/s
            _sub(pb, "joint", name=f"pad_{side}_slide", type="slide", axis=_fmt(0, 0, sgn),
                 range=_fmt(0, 0.9 * pt), stiffness="750", damping="12", armature="0.1",
                 solreflimit="0.002 1")
            _sub(pb, "geom", name=f"pad_{side}", size=size, mass="0.001", rgba="0.95 0.85 0.2 1",
                 **{"class": "pad"})

    # ---- conveyor (visual base + kinematic plates driven by the env)
    if t.shape == "straight":
        _straight_belt(wb, t)
    else:
        _stadium_belt(wb, t)

    for i in range(t.n_plates):
        p = _sub(wb, "body", name=f"plate{i}", pos=_fmt(t.near_x, 0, t.height))
        _sub(p, "joint", name=f"plate{i}_x", type="slide", axis="1 0 0", damping="0")
        _sub(p, "joint", name=f"plate{i}_y", type="slide", axis="0 1 0", damping="0")
        _sub(p, "geom", name=f"plate{i}", type="cylinder", size=_fmt(t.plate_radius, 0.004),
             pos="0 0 0.004", material="plate", mass="0.5", friction="0.9 0.01 0.001")
        _sub(p, "geom", type="cylinder", size=_fmt(t.plate_radius * 0.75, 0.0006), pos="0 0 0.0085",
             rgba="0.95 0.8 0.3 1" if i % 2 else "0.95 0.55 0.3 1", contype=0, conaffinity=0)

    # target sushi: free body. size/mass set by env at reset via model fields.
    s = _sub(wb, "body", name="sushi", pos=_fmt(t.near_x, -0.1, t.height + 0.03))
    _sub(s, "freejoint", name="sushi_free")
    if cfg.sushi_model == "split":
        _split_sushi(s, cfg)
    elif cfg.sushi_model == "balls":
        # the free "sushi" body stays as an invisible, non-colliding marker (SushiEnv looks it up);
        # the real sushi is the ball lattice
        from .balls import PARK, BallLattice, ball_bodies_xml
        s.set("pos", _fmt(*PARK)); s.set("gravcomp", "1")
        for gname in ("rice", "neta"):
            _sub(s, "geom", name=gname, type="box", size="0.001 0.001 0.001", rgba="0 0 0 0", mass="1e-5",
                 contype="0", conaffinity="0")
        ball_bodies_xml(wb, BallLattice(cfg.ball_n, cfg.ball_dims, cfg.ball_grade), _sub, _fmt,
                        contact_timeconst=cfg.contact_timeconst, root=root)
    else:
        _sub(s, "geom", name="rice", type="box", size="0.024 0.011 0.008", pos="0 0 0", rgba="0.97 0.97 0.93 1",
             mass="0.02", friction="1.0 0.01 0.001", condim="4", solref="0.006 1", solimp="0.9 0.98 0.002")
        _sub(s, "geom", name="neta", type="box", size="0.027 0.012 0.0025", pos="0 0 0.0105",
             rgba="0.98 0.45 0.3 1", mass="0.006", friction="1.0 0.01 0.001", condim="4",
             solref="0.006 1", solimp="0.9 0.98 0.002")

    # drop-off plate
    _sub(wb, "geom", name="place_plate", type="cylinder", size="0.05 0.004",
         pos=_fmt(cfg.place_xy[0], cfg.place_xy[1], 0.004), rgba="0.85 0.93 0.97 1",
         friction="0.9 0.01 0.001")

    # fixed camera: looks at pick zone + 15 cm upstream (slide p.27)
    cam_pos = (0.08, -0.32, 0.42)
    look = (t.near_x + 0.01, -0.06, t.height)
    _sub(wb, "camera", name="front", mode="fixed", fovy="55", **_lookat(cam_pos, look))
    # overview camera for videos
    _sub(wb, "camera", name="overview", mode="fixed", fovy="50", **_lookat((-0.35, -0.75, 0.75), (0.25, 0, 0.08)))

    act = _sub(root, "actuator")
    # Cello = position-controlled servos. kp/forcerange are guesses for rx8-u50 servos.
    for i in range(1, 7):
        _sub(act, "position", name=f"Motor_{i-1}", joint=f"joint{i}", kp="150", kv="3.0",
             forcerange="-8 8", inheritrange="1")
    # gripper: position servo on left finger, right finger mirrored by equality.
    # ctrl in metres of finger travel: 0 = open, -0.025 = fully closed.
    # Squeeze force ~= kp * (commanded - actual) -> this is the "angle difference" of slide 5.
    _sub(act, "position", name="gripper", joint="joint7_left", kp=f"{cfg.grip_kp:g}", kv=f"{cfg.grip_kv:g}",
         forcerange=_fmt(-cfg.grip_force, cfg.grip_force), ctrlrange="-0.025 0")
    eq = _sub(root, "equality")
    _sub(eq, "joint", joint1="joint7_right", joint2="joint7_left", polycoef="0 1 0 0 0",
         solref="0.004 1")
    ex = _sub(root, "contact")
    for b in ("base_link", "link1", "link2", "link3", "link4", "link5", "link6"):
        _sub(ex, "exclude", body1=b, body2="link7_left")
        _sub(ex, "exclude", body1=b, body2="link7_right")
    _sub(ex, "exclude", body1="link7_left", body2="link7_right")

    sens = _sub(root, "sensor")
    _sub(sens, "actuatorfrc", name="grip_force", actuator="gripper")
    for i in range(6):
        _sub(sens, "actuatorfrc", name=f"Motor_{i}_frc", actuator=f"Motor_{i}")

    ET.indent(root)
    return ET.tostring(root, encoding="unicode")



def _split_sushi(s, cfg):
    """Rice-only sushi (plan W2 simple version): two halves side by side across the width,
    the second one on a slide joint with a spring. Squeezing across the width compresses the
    joint, so compression = -qpos and the whole-sushi stiffness = joint stiffness (N/m).
    Sizes, masses, stiffness, damping and friction are overwritten per episode by the env."""
    hx, hw, hz = 0.024, 0.0115 / 2, 0.010          # 48 x 23 x 20 mm, each half 11.5 mm wide
    con = dict(condim="4", friction="0.6 0.01 0.001", solref=f"{cfg.contact_timeconst:g} 1",
               solimp="0.95 0.99 0.0005")
    _sub(s, "geom", name="rice", type="box", size=_fmt(hx, hw, hz), pos=_fmt(0, -hw, 0),
         rgba="0.97 0.97 0.93 1", mass="0.008", **con)
    # kept so code that looks up "neta" still works; invisible, massless, no collisions
    _sub(s, "geom", name="neta", type="box", size="0.001 0.001 0.001", pos="0 0 0", rgba="0 0 0 0",
         mass="1e-6", contype="0", conaffinity="0")
    b = _sub(s, "body", name="sushi_b", pos="0 0 0")
    _sub(b, "joint", name="sushi_squeeze", type="slide", axis="0 1 0", range=_fmt(-0.6 * 4 * hw, 0),
         stiffness="1000", damping="5", armature="0.02")
    _sub(b, "geom", name="rice_b", type="box", size=_fmt(hx, hw, hz), pos=_fmt(0, hw, 0),
         rgba="0.97 0.97 0.93 1", mass="0.008", **con)


def _stadium_belt(wb, t):
    """Original kaiten loop: two straights + two semicircles."""
    cx = t.near_x + t.radius
    hz = t.height / 2
    belt_w = 2 * t.plate_radius + 0.02
    conv = _sub(wb, "body", name="conveyor", pos=_fmt(cx, 0, 0))
    _sub(conv, "geom", type="box", size=_fmt(t.radius + belt_w / 2, t.straight_len / 2, hz - 0.002),
         pos=_fmt(0, 0, hz - 0.002), material="belt", contype=0, conaffinity=0)
    for sy in (1, -1):
        _sub(conv, "geom", type="cylinder", size=_fmt(t.radius + belt_w / 2, hz - 0.002),
             pos=_fmt(0, sy * t.straight_len / 2, hz - 0.002), material="belt", contype=0, conaffinity=0)
    _sub(conv, "geom", type="box", size=_fmt(t.radius - belt_w / 2, t.straight_len / 2, 0.004),
         pos=_fmt(0, 0, t.height + 0.002), rgba="0.12 0.16 0.35 1", contype=0, conaffinity=0)
    # red arrow-ish marker for direction on near side
    _sub(conv, "geom", type="box", size="0.004 0.02 0.002", pos=_fmt(-t.radius - belt_w / 2 - 0.01, 0, 0.002),
         rgba="0.9 0.15 0.1 1", contype=0, conaffinity=0)


def _straight_belt(wb, t):
    """One straight belt (length x width) along +y, centred in front of the arm."""
    hz = t.height / 2
    conv = _sub(wb, "body", name="conveyor", pos=_fmt(t.near_x, 0, 0))
    # frame + belt surface
    _sub(conv, "geom", type="box", size=_fmt(t.width / 2 + 0.01, t.length / 2, hz - 0.003),
         pos=_fmt(0, 0, hz - 0.003), rgba="0.55 0.57 0.6 1", contype=0, conaffinity=0)
    _sub(conv, "geom", type="box", size=_fmt(t.width / 2, t.length / 2, 0.0015),
         pos=_fmt(0, 0, t.height - 0.0015), material="belt", contype=0, conaffinity=0)
    # end rollers and side rails
    for sy in (1, -1):
        _sub(conv, "geom", type="cylinder", size=_fmt(hz - 0.003, t.width / 2 + 0.01),
             pos=_fmt(0, sy * t.length / 2, hz - 0.003), euler="0 1.5708 0", rgba="0.4 0.42 0.45 1",
             contype=0, conaffinity=0)
    for sx in (1, -1):
        _sub(conv, "geom", type="box", size=_fmt(0.004, t.length / 2, 0.006),
             pos=_fmt(sx * (t.width / 2 + 0.006), 0, t.height + 0.003), rgba="0.7 0.72 0.75 1",
             contype=0, conaffinity=0)
    # red marker at the pick zone on the near side
    _sub(conv, "geom", type="box", size="0.004 0.02 0.002", pos=_fmt(-t.width / 2 - 0.02, 0, 0.002),
         rgba="0.9 0.15 0.1 1", contype=0, conaffinity=0)

def _lookat(pos, target, up=(0, 0, 1)):
    import numpy as np
    pos, target, up = map(lambda v: np.asarray(v, float), (pos, target, up))
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    x = np.cross(fwd, up); x /= np.linalg.norm(x)
    y = np.cross(x, fwd)
    return {"pos": _fmt(*pos), "xyaxes": _fmt(*x, *y)}


def build_model(cfg: SceneCfg | None = None) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(build_xml(cfg))


if __name__ == "__main__":
    m = build_model()
    print("nq", m.nq, "nu", m.nu, "ngeom", m.ngeom)
    (ASSETS / "scene_dump.xml").write_text(build_xml())

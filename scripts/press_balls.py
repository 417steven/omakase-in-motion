"""Virtual press test of the ball sushi, fitted to the team's press test.

The real test (measurements/press_test_2026-12-07.csv): the sushi lies on a platform, a light
disk (8.7 g) rests on top (deformation 0 = disk only), fingers push the disk down at ~0.8 mm/s
to ~13 mm, then let go; the deformation left with only the disk on top is the permanent set.
This script does the same with a kinematic disk and compares the loading curve and the set.

  python scripts/press_balls.py --show                       # default material, one run, plot
  python scripts/press_balls.py --fit 2000 --workers 100     # random search + refinement
  python scripts/press_balls.py --mat results_balls/press_fit.json --show --width-test

Writes results_balls/press_search.csv, press_fit.json, press_fit.png (and width_test.png).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, replace
from pathlib import Path

import mujoco
import numpy as np

from omakase.balls import REAL_DIMS, REAL_MASS, BallLattice, BallMaterial, BallState, BondModel, ball_bodies_xml
from omakase.scene import _fmt, _sub

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "measurements" / "press_test_2026-12-07.csv"
DISK_W = 0.0853            # N, disk weight (baseline: deformation 0 = disk only)
GRID = np.arange(1.5, 13.01, 0.5)   # mm, the shared range of the three trials
D_MAX = 13.2e-3            # m, the trials went to 13.05-13.26 mm

# The two press tests (2026-12-15). "disk": the 8.7 g disk wider than the sushi (2026-12-07), so the
# pressed area grows as it flattens. "tool": a 3.6 g pad the size of the Cello finger's gripping face
# (25 mm across the sushi x 31.5 mm along it, centred), so the rice at both ends escapes past it and the
# area stays the same. Its trials went to 14.7 / 18.0 / 15.2 mm, so the set target is taken from trials
# 1 and 3 (peaks 14.74 / 15.16 mm) as the press depth minus their mean spring-back.
TESTS = dict(
    disk=dict(csv=CSV, half=(0.04, 0.022), weight=DISK_W, grid=GRID, d_max=D_MAX, set_peaks=None,
              label="8.7 g 圓盤"),
    tool=dict(csv=ROOT / "measurements" / "press_test_cello_pad.csv", half=(0.01575, 0.0125), weight=0.0353,
              grid=np.arange(1.5, 14.51, 0.5), d_max=14.95e-3, set_peaks=(14.0, 16.0),
              label="25×31.5 mm 夾爪面壓頭"),
)
# 2026-12-16: the pad-test sushi stood 27.0-29.9 mm (mean 28.8) on the video, the disk-test one 23.3-26.1
# (mean 24.3, the model's 24 mm), measured the same way. fit_joint (24 mm block in both tests) matched the pad
# curve to ~10.5 mm and then jammed with ~13.5 mm left under the pad. "tool29": the same pad test on a 29 mm
# tall block (length, width and density unchanged, so 29/24 of the mass)
TESTS["tool29"] = dict(TESTS["tool"], height=0.029, label="25×31.5 mm 夾爪面壓頭（壽司高 29 mm）")


# ----------------------------------------------------------------------------- real data
def load_real(path=None, test="disk"):
    """mean loading curve on the test's grid (equal weight per trial, repeated readings grouped) and the
    mean permanent set after release (tool: press depth - mean spring-back of the trials that peaked in
    set_peaks)"""
    spec = TESTS[test]
    rows = list(csv.DictReader(open(path or spec["csv"], encoding="utf-8")))
    curves, sets, back, raw = [], [], [], {}
    for tr in sorted({r["trial"] for r in rows}):
        rs = [r for r in rows if r["trial"] == tr]
        load = [r for r in rs if r["phase"] == "loading" and r["applied_force_N"]
                and "tilt" not in r["deformation_quality"] and "interpolated" not in r["deformation_quality"]]
        dd = np.array([float(r["deformation_mm"]) for r in load]); ff = np.array([float(r["applied_force_N"]) for r in load])
        raw[tr] = (dd, ff)
        u = np.unique(dd)
        med = np.array([np.median(ff[dd == x]) for x in u])
        curves.append(np.interp(spec["grid"], u, med))
        after = [float(r["deformation_mm"]) for r in rs if r["phase"] == "after_release"]
        if after:
            sets.append(after[-1])
            if spec["set_peaks"] and spec["set_peaks"][0] <= dd.max() <= spec["set_peaks"][1]:
                back.append(dd.max() - after[-1])
    set_mm = 1000 * spec["d_max"] - float(np.mean(back)) if spec["set_peaks"] else float(np.mean(sets))
    return dict(F=np.mean(curves, 0), F_trials=np.array(curves), set_mm=set_mm, sets=sets, raw=raw, grid=spec["grid"],
                test=test)


def first_cross(x, y, level):
    """x where y first reaches level (linear between samples); None if never"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    k = np.flatnonzero(y >= level)
    if len(k) == 0:
        return None
    k = int(k[0])
    if k == 0:
        return float(x[0])
    return float(x[k - 1] + (level - y[k - 1]) * (x[k] - x[k - 1]) / (y[k] - y[k - 1]))


# ----------------------------------------------------------------------------- sim
_CACHE = {}


def build(lat: BallLattice, timestep, mu=0.55, disk_mu=0.9, video=False, half=TESTS["disk"]["half"]):
    """video=True only adds looks (lights, colours, a bigger offscreen buffer); the physics is the same.
    half: the pressing box's half size along the sushi length and width, m (TESTS[...]["half"])"""
    root = ET.Element("mujoco", model="press_balls")
    _sub(root, "option", timestep=timestep, integrator="implicitfast", cone="elliptic", impratio="10")
    look = {}
    if video:
        vis = _sub(root, "visual")
        _sub(vis, "global", offwidth="1280", offheight="960")
        _sub(vis, "headlight", ambient="0.35 0.35 0.35", diffuse="0.45 0.45 0.45", specular="0.05 0.05 0.05")
        look = dict(floor=dict(rgba="0.80 0.80 0.78 1"), disk=dict(rgba="0.25 0.45 0.75 0.45"))
    wb = _sub(root, "worldbody")
    if video:
        _sub(wb, "light", directional="true", pos="0.1 -0.2 0.4", dir="-0.25 0.5 -1", diffuse="0.5 0.5 0.5")
    tc = os.environ.get("PRESS_CONTACT_TC")      # contact-stiffness probe (2026-12-10): floor and disk too
    hard = dict(solref=f"{float(tc):g} 1", solimp="0.95 0.99 0.0005") if tc else {}
    _sub(wb, "geom", name="floor", type="plane", size="0.2 0.2 0.01", friction=f"{disk_mu:g} 0.005 0.0001",
         **look.get("floor", {}), **hard)
    ball_bodies_xml(wb, lat, _sub, _fmt, friction=mu, park=(0, 0, 0.1), root=root)
    b = _sub(wb, "body", name="disk", mocap="true", pos="0 0 0.2")
    _sub(b, "geom", name="disk", type="box", size=f"{half[0]:g} {half[1]:g} 0.003", friction=f"{disk_mu:g} 0.005 0.0001",
         solref=f"{float(tc) if tc else 0.004:g} 1", solimp="0.95 0.99 0.0005", **look.get("disk", {}))
    # width test: two kinematic pads like the gripper's (10 mm along the length, 20 mm tall)
    for s in ("l", "r"):
        b = _sub(wb, "body", name=f"pad_{s}", mocap="true", pos="0 0 0.5")
        _sub(b, "geom", name=f"pad_{s}", type="box", size="0.005 0.0025 0.010", friction=f"{mu:g} 0.005 0.0001",
             solref=f"{float(tc) if tc else 0.004:g} 1", solimp="0.95 0.99 0.0005")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def _setup(mat: BallMaterial, n, timestep, video=False, half=TESTS["disk"]["half"], height=None):
    """height: block height, m (None = REAL_DIMS); the mass scales with it (same density)"""
    dims = (REAL_DIMS[0], REAL_DIMS[1], height or REAL_DIMS[2])
    mass = REAL_MASS * dims[2] / REAL_DIMS[2]
    key = (tuple(n), timestep, video, tuple(half)) + ((height,) if height else ())
    if key not in _CACHE:
        # n: (nx, ny, nz) uniform grid, or ("g", fine_mm, coarse_mm, band_mm, nz) locally refined
        # or ("nigiri", fine_mm, coarse_mm, band_mm, exp, collide) shaped, middle band refined
        lat = (BallLattice(dims=dims, grade=n[1:]) if n[0] == "g" else BallLattice(dims=dims, grade=n) if n[0] == "nigiri"
               else BallLattice(n, dims))
        m = build(lat, timestep, video=video, half=half)
        _CACHE[key] = (lat, m, BallState(m, lat))
    lat, m, bs = _CACHE[key]
    d = mujoco.MjData(m)
    bs.set_mass(m, mass)
    mujoco.mj_setConst(m, d)
    bonds = BondModel(lat, mat, mass / lat.N)
    bs.place(d, lat.world((0, 0, dims[2] / 2 + 0.0003), 0.0))
    return lat, m, d, bs, bonds


def _force(m, d, gid, others):
    f, c6 = 0.0, np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        if (c.geom1 == gid and c.geom2 in others) or (c.geom2 == gid and c.geom1 in others):
            mujoco.mj_contactForce(m, d, i, c6)
            f += abs(c6[0])
    return f


def run_press(mat: BallMaterial, n=(6, 3, 3), timestep=1 / 4800, speed=0.002, fps=60, d_max=None,
              on_frame=None, free_s=0.0, test="disk"):
    """returns dict(delta_mm, force_N (loading), set_mm, pieces, broken, ok).
    test: "disk" or "tool" (TESTS): the pressing box, its weight (zero / end of the stroke) and the depth.
    on_frame(phase, delta_mm or None, force_N, m, d, bonds) is called after every frame (for videos);
    phase is "settle", "load" or "unload"; delta is None until the disk first carries the load.
    free_s > 0 (videos, 2026-12-10): after the unload the disk goes up 4 mm more and the sushi is left
    alone for free_s s, phase "free" with delta = how much lower its top is than before the press, and
    free_set_mm = that at the end (does it keep springing back once nothing touches it?)"""
    spec = TESTS[test]
    d_max = spec["d_max"] if d_max is None else d_max
    tool_w = spec["weight"]
    lat, m, d, bs, bonds = _setup(mat, n, timestep, video=on_frame is not None, half=spec["half"],
                                  height=spec.get("height"))
    cb = on_frame or (lambda *a: None)
    nsub = int(round(1 / fps / timestep))
    disk = m.body("disk").mocapid[0]
    gdisk = m.geom("disk").id
    balls = bs.geom_set

    def advance():
        fs = []
        for k in range(nsub):
            bs.apply(d, bonds.forces(bs.P(d), bs.V(d)))
            mujoco.mj_step(m, d)
            if k % 8 == 7:
                fs.append(_force(m, d, gdisk, balls))
        return float(np.mean(fs)) if fs else 0.0

    def bad():
        if np.isfinite(d.qpos).all() and np.abs(bs.V(d)).max() <= 2.0:
            return False
        V = np.nan_to_num(np.abs(bs.V(d)), nan=1e9).max(1)
        a = int(np.argmax(V))
        print(f"BLOWUP t={d.time:.4f} s, ball {a} at {np.round(1000 * lat.pos[a], 2)} mm (rest, block frame), "
              f"|v| {V[a]:.3g} m/s, min bond L/L0 at the last force call {getattr(bonds, 'min_ratio', float('nan')):.3f}",
              flush=True)
        return True

    for _ in range(int(0.2 * fps)):                      # settle on the floor
        f = advance()
        if bad():
            return dict(ok=False)
        cb("settle", None, f, m, d, bonds)
    top = float((bs.P(d)[:, 2] + lat.radii).max())
    top0 = top
    z = top + 0.001
    z0, dl, fl = None, [], []
    t_lim = int((d_max / speed + 4.0) * fps)
    for _ in range(t_lim):                                # load
        z -= speed / fps
        d.mocap_pos[disk] = (0, 0, z + 0.003)
        f = advance()
        if bad():
            return dict(ok=False)
        if z0 is None:
            if f >= tool_w:
                z0 = z
            cb("load", None if z0 is None else 0.0, f, m, d, bonds)
            continue
        dl.append(z0 - z); fl.append(f)
        cb("load", 1000 * (z0 - z), f, m, d, bonds)
        if z0 - z >= d_max:
            break
    if z0 is None or not dl:
        return dict(ok=False)
    set_mm = None
    # unload: lift until only the disk weight is left. Up to the whole stroke + 1 s: a finer lattice can
    # spring back more than the 6 mm that the old fixed 3 s allowed (200 balls never got there)
    for _ in range(int((d_max / speed + 1.0) * fps)):
        z += speed / fps
        d.mocap_pos[disk] = (0, 0, z + 0.003)
        f = advance()
        if bad():
            return dict(ok=False)
        cb("unload", 1000 * (z0 - z), f, m, d, bonds)
        if f < tool_w:
            set_mm = 1000 * (z0 - z)
            break
    free_set_mm = None
    if free_s > 0 and set_mm is not None:
        for k in range(int((1.0 + free_s) * fps)):
            if k < fps:
                z += 0.004 / fps
                d.mocap_pos[disk] = (0, 0, z + 0.003)
            f = advance()
            if bad():
                return dict(ok=False)
            free_set_mm = 1000 * (top0 - float((bs.P(d)[:, 2] + lat.radii).max()))
            cb("free", free_set_mm, f, m, d, bonds)
    return dict(ok=True, delta_mm=1000 * np.array(dl), force_N=np.array(fl), set_mm=set_mm,
                free_set_mm=free_set_mm, pieces=bonds.pieces(), broken=bonds.n_broken)


def run_width(mat: BallMaterial, n=(6, 3, 3), timestep=1 / 4800, speed=0.002, fps=60, c_max=0.010):
    """squeeze across the width between two gripper-sized pads (how the gripper loads it);
    returns compression (mm), force (N), permanent width set (mm) and pieces along the way"""
    lat, m, d, bs, bonds = _setup(mat, n, timestep)
    nsub = int(round(1 / fps / timestep))
    pads = {s: m.body(f"pad_{s}").mocapid[0] for s in "lr"}
    gl = m.geom("pad_l").id
    balls = bs.geom_set
    for _ in range(int(0.2 * fps)):
        for _ in range(nsub):
            bs.apply(d, bonds.forces(bs.P(d), bs.V(d))); mujoco.mj_step(m, d)
    W = REAL_DIMS[1]
    zc = 0.012                                            # pad centre 12 mm above the floor (as GRASP_H)
    gap = W + 0.001
    out = dict(comp_mm=[], force_N=[], set_mm=[], pieces=[])
    while W - gap < c_max:
        gap -= speed / fps
        for s, sg in (("l", 1), ("r", -1)):
            d.mocap_pos[pads[s]] = (0, sg * (gap / 2 + 0.0025), zc)
        fs = []
        for k in range(nsub):
            bs.apply(d, bonds.forces(bs.P(d), bs.V(d))); mujoco.mj_step(m, d)
            if k % 8 == 7:
                fs.append(_force(m, d, gl, balls))
        out["comp_mm"].append(1000 * (W - gap)); out["force_N"].append(float(np.mean(fs)))
        out["set_mm"].append(1000 * bonds.width_set()); out["pieces"].append(bonds.pieces() if bonds.changed else
                                                                              (out["pieces"][-1] if out["pieces"] else 1))
        bonds.changed = False
    return {k: np.array(v) for k, v in out.items()}


# ----------------------------------------------------------------------------- fit
REAL = None


def loss(res, real):
    if not res.get("ok") or res.get("set_mm") is None:
        return 1e3, {}
    F = np.interp(real.get("grid", GRID), res["delta_mm"], res["force_N"])
    rmse = float(np.sqrt(np.mean((F - real["F"]) ** 2)))
    rel = float(np.mean(np.abs(F - real["F"]) / (real["F"] + 0.5)))
    set_err = abs(res["set_mm"] - real["set_mm"])
    pieces_pen = 5.0 if res["pieces"] >= 2 else 0.0
    L = rmse + 2.0 * rel + 0.3 * set_err + pieces_pen
    return L, dict(rmse_N=rmse, rel=rel, set_mm=res["set_mm"], set_err_mm=set_err, pieces=res["pieces"],
                   broken=res["broken"])


SPACE = dict(E=(2e4, 2e5), sy0=(10, 2000), sy1=(300, 3e4), sy2=(300, 6e4), st=(500, 5e4))


def _eval(args):
    params, n, timestep, speed = args
    global REAL
    if REAL is None:
        REAL = load_real()
    mat = replace(BallMaterial(), **params)
    t0 = time.time()
    L, info = loss(run_press(mat, n, timestep, speed), REAL)
    return dict(**params, loss=L, sec=round(time.time() - t0, 2), **info)


def search(N, workers, n, timestep, speed, seed=0):
    rng = np.random.default_rng(seed)
    lo = {k: math.log(v[0]) for k, v in SPACE.items()}; hi = {k: math.log(v[1]) for k, v in SPACE.items()}
    jobs = [({k: float(math.exp(rng.uniform(lo[k], hi[k]))) for k in SPACE}, n, timestep, speed) for _ in range(N)]
    out = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for k, r in enumerate(pool.imap_unordered(_eval, jobs, chunksize=2)):
            out.append(r)
            if (k + 1) % 200 == 0:
                print(f"  round 1: {k+1}/{N}  best {min(o['loss'] for o in out):.3f}", flush=True)
        # round 2: perturb the 10 best
        best = sorted(out, key=lambda r: r["loss"])[:10]
        jobs = []
        for _ in range(N // 2):
            b = best[rng.integers(len(best))]
            jobs.append(({k: float(b[k] * math.exp(rng.normal(0, 0.15))) for k in SPACE}, n, timestep, speed))
        for k, r in enumerate(pool.imap_unordered(_eval, jobs, chunksize=2)):
            out.append(r)
            if (k + 1) % 200 == 0:
                print(f"  round 2: {k+1}/{len(jobs)}  best {min(o['loss'] for o in out):.3f}", flush=True)
    return sorted(out, key=lambda r: r["loss"])


def st_lower_bound(mat, n, timestep, speed, lo=100.0, hi=None, iters=7):
    """smallest tensile strength that survives the press test in one piece (bisection, log scale)"""
    hi = hi or mat.st * 4
    if run_press(replace(mat, st=hi), n, timestep, speed).get("pieces", 9) >= 2:
        return None
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        r = run_press(replace(mat, st=mid), n, timestep, speed)
        if r.get("ok") and r["pieces"] == 1:
            hi = mid
        else:
            lo = mid
    return hi


# ----------------------------------------------------------------------------- plots
def plot(res, real, path, title, width=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncol = 2 if width is not None else 1
    fig, axs = plt.subplots(1, ncol, figsize=(6.4 * ncol, 4.4))
    ax = axs[0] if ncol == 2 else axs
    for tr, (dd, ff) in real["raw"].items():
        ax.plot(dd, ff, ".", ms=3, color="0.7", label="real trials" if tr == "1" else None)
    ax.plot(GRID, real["F"], color="0.2", lw=2, label="real mean")
    if res.get("ok"):
        ax.plot(res["delta_mm"], res["force_N"], color="tab:blue", lw=2, label="ball sushi (sim)")
        if res.get("set_mm") is not None:
            ax.axvline(res["set_mm"], color="tab:blue", ls="--", lw=1)
            ax.text(res["set_mm"], 0.5, f" sim set {res['set_mm']:.1f} mm", color="tab:blue", fontsize=8)
    ax.axvline(real["set_mm"], color="0.2", ls="--", lw=1)
    ax.text(real["set_mm"], 1.5, f" real set {real['set_mm']:.1f} mm", color="0.2", fontsize=8)
    ax.set_xlabel("compression from disk-only baseline (mm)"); ax.set_ylabel("total load (N)")
    ax.set_title("press from the top (as the real test)"); ax.legend(frameon=False, fontsize=8)
    ax.set_xlim(0, 14); ax.set_ylim(0, 15)
    if width is not None:
        ax = axs[1]
        ax.plot(width["comp_mm"], width["force_N"], color="tab:orange", lw=2, label="pad force")
        ax2 = ax.twinx()
        ax2.plot(width["comp_mm"], width["set_mm"], color="tab:green", lw=1.5, label="permanent width set")
        ax2.axhline(2.5, color="tab:green", ls=":", lw=1)
        ax.set_xlabel("squeeze across the width (mm)"); ax.set_ylabel("force per pad (N)")
        ax2.set_ylabel("permanent width set (mm)", color="tab:green")
        ax.set_title("squeezed between two gripper-sized pads")
        ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", type=int, default=0, help="random-search samples (round 2 adds half as many)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--n", type=int, nargs=3, default=[6, 3, 3])
    ap.add_argument("--grade", type=float, nargs=4, default=None, metavar=("FINE_MM", "COARSE_MM", "BAND_MM", "NZ"),
                    help="locally refined lattice instead of --n (omakase.balls.BallLattice grade)")
    ap.add_argument("--nigiri", type=float, nargs="+", default=None,
                    help="FINE_MM COARSE_MM BAND_MM EXP COLLIDE [CORE]: nigiri-shaped lattice, small balls only in the "
                         "middle band; COLLIDE 1 = unbonded balls collide; CORE e.g. 0.3 = hard core at 0.3 x rest length")
    ap.add_argument("--timestep", type=float, default=1 / 4800)
    ap.add_argument("--speed", type=float, default=0.002, help="m/s; the model is rate independent (real ~0.8 mm/s)")
    ap.add_argument("--mat", default=None, help="json with BallMaterial fields (e.g. press_fit.json)")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--width-test", action="store_true")
    ap.add_argument("--out", default="results_balls")
    args = ap.parse_args()
    if args.grade:
        args.n = ["g", *args.grade[:3], int(args.grade[3])]
    if args.nigiri:
        args.n = ["nigiri", *args.nigiri[:4], int(args.nigiri[4]), *args.nigiri[5:]]
    out = ROOT / args.out; out.mkdir(parents=True, exist_ok=True)
    real = load_real()
    print(f"real: set {real['set_mm']:.2f} mm (trials {real['sets']}), F at 2/5/10/13 mm = "
          + " ".join(f"{np.interp(x, GRID, real['F']):.2f}" for x in (2, 5, 10, 13)))
    mat = BallMaterial()
    if args.mat:
        j = json.loads(Path(args.mat).read_text(encoding="utf-8"))
        mat = replace(mat, **{k: v for k, v in j.get("material", j).items() if k in asdict(mat)})
    if args.fit:
        t0 = time.time()
        rows = search(args.fit, args.workers, tuple(args.n), args.timestep, args.speed)
        with open(out / "press_search.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        b = rows[0]
        mat = replace(mat, **{k: b[k] for k in SPACE})
        print(f"search done in {time.time()-t0:.0f}s; best loss {b['loss']:.3f} rmse {b.get('rmse_N')} set {b.get('set_mm')}")
        st_min = st_lower_bound(mat, tuple(args.n), args.timestep, args.speed)
        if st_min is not None:                     # GUESS: 1.5 x the least that survives the press test,
            mat = replace(mat, st=max(b["st"], 1.5 * st_min))   # never below the fitted value
        json_out = dict(material=asdict(mat), n=args.n, timestep=args.timestep, speed=args.speed,
                        st_min_survive=st_min, best_search_row=b, real_set_mm=real["set_mm"])
        (out / "press_fit.json").write_text(json.dumps(json_out, indent=1), encoding="utf-8")
        args.show = True
    if args.show:
        t0 = time.time()
        res = run_press(mat, tuple(args.n), args.timestep, args.speed)
        L, info = loss(res, real)
        print(f"press run {time.time()-t0:.1f}s ok={res.get('ok')} loss={L:.3f} {info}")
        width = run_width(mat, tuple(args.n), args.timestep, args.speed) if args.width_test or args.fit else None
        if width is not None:
            k05 = first_cross(width["comp_mm"], width["force_N"], 0.5)     # the force is not monotonic (the
            c25 = first_cross(width["comp_mm"], width["set_mm"], 2.5)      # block slips out at large squeeze)
            print(f"width test: 0.5 N per pad at {k05} mm squeeze; permanent set reaches 2.5 mm at {c25} mm squeeze; "
                  f"pieces at end {width['pieces'][-1]}")
            summ = dict(comp_at_0p5N_mm=None if k05 is None else float(k05),
                        squeeze_for_2p5mm_set_mm=None if c25 is None else float(c25),
                        pieces_end=int(width["pieces"][-1]))
            (out / "width_test.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
        lst = lambda a: [round(float(x), 4) for x in a]
        curve = dict(material=asdict(mat), loss=L, info={k: (float(v) if v is not None else None) for k, v in info.items()},
                     sim=dict(delta_mm=lst(res.get("delta_mm", [])), force_N=lst(res.get("force_N", [])),
                              set_mm=res.get("set_mm"), pieces=res.get("pieces"), broken=res.get("broken")),
                     real=dict(grid_mm=lst(GRID), F_mean=lst(real["F"]), set_mm=real["set_mm"], sets=real["sets"],
                               raw={tr: dict(d=lst(dd), F=lst(ff)) for tr, (dd, ff) in real["raw"].items()}),
                     width=None if width is None else {k: lst(v) for k, v in width.items()})
        (out / "press_curve.json").write_text(json.dumps(curve), encoding="utf-8")
        try:
            plot(res, real, out / "press_fit.png",
                 f"ball sushi {str(args.n[0]) + ' ' + str(args.n[1:]) if isinstance(args.n[0], str) else f'{args.n[0]}x{args.n[1]}x{args.n[2]}'}  E={mat.E:.3g} sy=({mat.sy0:.3g}, {mat.sy1:.3g}, {mat.sy2:.3g}) "
                 f"st={mat.st:.3g} Pa  loss={L:.2f}", width)
            print("wrote", out / "press_fit.png")
        except ImportError as e:
            print(f"no plot ({e}); curves in {out / 'press_curve.json'} (scripts/plot_balls.py --press)")


if __name__ == "__main__":
    main()

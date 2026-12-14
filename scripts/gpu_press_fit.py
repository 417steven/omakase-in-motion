"""Fit the ball-sushi material to the team's press test with many candidates at once on one GPU
(mujoco_warp; 2026-12-09). Same protocol and loss as press_balls.py --fit, but every GPU world runs
its own material (E, sy0, sy1, sy2; no tensile break = the "notear" fit), so a whole random-search
round is one batched run.

The disk is not a mocap body here: it hangs on a z slide with a stiff position actuator (a load
cell), so the force on the block of every world is m_disk g - actuator_force (quasi-static) and the
compression is read from the disk's actual position. --backend cpu runs the same model and loop on
the CPU (mujoco + numpy bonds) for one material, to check the GPU against.

  # check GPU vs CPU on the nominal material (one world each)
  python scripts/gpu_press_fit.py --backend cpu --nigiri 2.5 4 20 3 1 0 1.2 0 3.0 3.0 3.5 3.75 --out results_balls/gpufit/check_cpu
  python scripts/gpu_press_fit.py --backend gpu --nworld 1 --nigiri ... --out results_balls/gpufit/check_gpu
  # fit: round 1 = nworld random materials, round 2 = nworld around the best 10 %
  python scripts/gpu_press_fit.py --backend gpu --nworld 512 --rounds 2 --nigiri ... --out results_balls/gpufit/fit
Writes <out>/runs.csv (every material and its loss), <out>/press_fit.json (best, press_balls --mat
format) and <out>/curves.npz (force / compression per world).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

DISK_W = 0.0853          # N, the 8.7 g disk (press_balls.DISK_W)
D_MAX = 13.2e-3          # m past the first contact
KP, DISK_M = 1.0e5, 0.0087
KV = 2.0 * (KP * DISK_M) ** 0.5
SPACE = dict(E=(5e4, 8e5), sy0=(10, 5000), sy1=(300, 1e5), sy2=(300, 2e5))   # wider than press_balls (finer lattices)


def lattice(args):
    from omakase.ball_lattice import BallLattice, REAL_DIMS
    if args.nigiri:
        g = ("nigiri", *args.nigiri[:4], int(args.nigiri[4]), *args.nigiri[5:])
        return BallLattice(grade=g)
    return BallLattice(tuple(args.n), REAL_DIMS)


def build(lat, timestep, mu=0.55, disk_mu=0.9):
    """press_balls.build with the disk on an actuated z slide (load cell) instead of a mocap body"""
    import mujoco
    from press_balls import _fmt, _sub
    from omakase.balls import ball_bodies_xml
    root = ET.Element("mujoco", model="press_balls_gpu")
    _sub(root, "option", timestep=timestep, integrator="implicitfast", cone="elliptic", impratio="10")
    wb = _sub(root, "worldbody")
    _sub(wb, "geom", name="floor", type="plane", size="0.2 0.2 0.01", friction=f"{disk_mu:g} 0.005 0.0001")
    ball_bodies_xml(wb, lat, _sub, _fmt, friction=mu, park=(0, 0, 0.1), root=root)
    b = _sub(wb, "body", name="disk", pos="0 0 0")
    _sub(b, "joint", name="disk_z", type="slide", axis="0 0 1", damping="0")
    _sub(b, "geom", name="disk", type="box", size="0.04 0.022 0.003", mass=f"{DISK_M:g}",
         friction=f"{disk_mu:g} 0.005 0.0001", solref="0.004 1", solimp="0.95 0.99 0.0005")
    act = _sub(root, "actuator")
    _sub(act, "position", name="cell", joint="disk_z", kp=f"{KP:g}", kv=f"{KV:g}", ctrllimited="false")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def bond_consts(lat, w_face, w_body):
    from omakase.ball_lattice import REAL_MASS
    w = np.array([1.0, w_face, w_body])[lat.kind]
    mb = REAL_MASS * lat.mfrac
    i, j = lat.bonds[:, 0], lat.bonds[:, 1]
    return dict(ksw=lat.bond_ks * w, Aw=lat.bond_area * w, mred=mb[i] * mb[j] / (mb[i] + mb[j]))


def schedule(top, fps, speed):
    """disk-centre targets per frame: settle 0.2 s above the block, down to 15 mm below the top,
    back up to the start (the loop stops early once every world is unloaded)"""
    z_start = top + 0.001 + 0.003
    z_bot = top - 0.015 + 0.003
    n_settle, dz = int(0.2 * fps), speed / fps
    down = np.arange(z_start - dz, z_bot - 1e-12, -dz)
    up = np.arange(z_bot + dz, z_start + 1e-12, dz)
    return np.concatenate([np.full(n_settle, z_start), down, up]), n_settle, len(down)


def analyse(F, Z, n_settle, n_down):
    """per world: press_balls.run_press-like result from force F and disk z per frame"""
    if not (np.isfinite(F).all() and np.isfinite(Z).all()):
        return dict(ok=False)
    z0 = None
    dl, fl = [], []
    for k in range(n_settle, n_settle + n_down):
        if z0 is None:
            if F[k] >= DISK_W:
                z0 = Z[k]
            continue
        dl.append(z0 - Z[k]); fl.append(F[k])
        if z0 - Z[k] >= D_MAX:
            break
    if z0 is None or not dl or dl[-1] < D_MAX - 0.5e-3:
        return dict(ok=False)
    set_mm = None
    for k in range(n_settle + n_down, len(F)):
        if F[k] < DISK_W:
            set_mm = 1000 * (z0 - Z[k])
            break
    return dict(ok=True, delta_mm=1000 * np.array(dl), force_N=np.array(fl), set_mm=set_mm, pieces=1, broken=0)


# ----------------------------------------------------------------------------- warp kernels
try:
    import warp as wp
except ImportError:                                   # CPU backend only
    wp = None

if wp is not None:
    @wp.kernel
    def zero_balls(dadr: wp.array2d(dtype=int), qfrc: wp.array2d(dtype=float)):
        w, a = wp.tid()
        for ax in range(3):
            qfrc[w, dadr[a, ax]] = 0.0

    @wp.kernel
    def bonds_k(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float),
                qadr: wp.array2d(dtype=int), dadr: wp.array2d(dtype=int), p0: wp.array(dtype=wp.vec3),
                bi: wp.array(dtype=int), bj: wp.array(dtype=int), L0: wp.array(dtype=float),
                ksw: wp.array(dtype=float), Aw: wp.array(dtype=float), mred: wp.array(dtype=float),
                E: wp.array(dtype=float), s0: wp.array(dtype=float), s1: wp.array(dtype=float),
                s2: wp.array(dtype=float), zeta: float, core: float,
                Lp: wp.array2d(dtype=float), qfrc: wp.array2d(dtype=float)):
        w, b = wp.tid()
        i = bi[b]
        j = bj[b]
        pi = p0[i] + wp.vec3(qpos[w, qadr[i, 0]], qpos[w, qadr[i, 1]], qpos[w, qadr[i, 2]])
        pj = p0[j] + wp.vec3(qpos[w, qadr[j, 0]], qpos[w, qadr[j, 1]], qpos[w, qadr[j, 2]])
        vi = wp.vec3(qvel[w, dadr[i, 0]], qvel[w, dadr[i, 1]], qvel[w, dadr[i, 2]])
        vj = wp.vec3(qvel[w, dadr[j, 0]], qvel[w, dadr[j, 1]], qvel[w, dadr[j, 2]])
        dv = pj - pi
        L = wp.length(dv) + 1.0e-9
        u = dv / L
        lp = Lp[w, b]
        ep = 1.0 - lp / L0[b]
        kk = E[w] * ksw[b]
        fy = (s0[w] + s1[w] * ep + s2[w] * ep * ep) * Aw[b]
        f = kk * (L - lp)
        if f < -fy:
            Lp[w, b] = L + fy / kk
            f = -fy
        if core > 0.0:
            f = f - kk * wp.max(core * L0[b] - L, 0.0)
        f = f + 2.0 * zeta * wp.sqrt(kk * mred[b]) * wp.dot(vj - vi, u)
        F = f * u
        for ax in range(3):
            wp.atomic_add(qfrc, w, dadr[i, ax], F[ax])
            wp.atomic_sub(qfrc, w, dadr[j, ax], F[ax])

    @wp.kernel
    def set_ctrl(ctrl: wp.array2d(dtype=float), z: wp.array(dtype=float)):
        w = wp.tid()
        ctrl[w, 0] = z[0]


# ----------------------------------------------------------------------------- CPU backend (1 material)
def run_cpu(args, lat, mat):
    import mujoco
    from omakase.balls import BallState, BondModel
    from omakase.ball_lattice import REAL_DIMS, REAL_MASS
    m = build(lat, args.timestep)
    bs = BallState(m, lat); bs.set_mass(m, REAL_MASS)
    d = mujoco.MjData(m); mujoco.mj_setConst(m, d)
    bs.place(d, lat.world((0, 0, REAL_DIMS[2] / 2 + 0.0003), 0.0))
    bonds = BondModel(lat, mat, REAL_MASS / lat.N)
    top = float((lat.pos[:, 2] + REAL_DIMS[2] / 2 + 0.0003 + lat.radii).max())
    zs, n_settle, n_down = schedule(top, args.fps, args.speed)
    jq = m.joint("disk_z").qposadr[0]
    d.qpos[jq] = zs[0]; d.ctrl[0] = zs[0]
    nsub = int(round(1 / args.fps / args.timestep))
    F, Z = [], []
    t0 = time.time()
    for k, z in enumerate(zs):
        d.ctrl[0] = z
        for _ in range(nsub):
            bs.apply(d, bonds.forces(bs.P(d), bs.V(d)))
            mujoco.mj_step(m, d)
        F.append(DISK_M * 9.81 - float(d.actuator_force[0])); Z.append(float(d.qpos[jq]))
        if not np.isfinite(F[-1]):
            break
        if k > n_settle + n_down and F[-1] < DISK_W:
            break
    wall = time.time() - t0
    steps = len(F) * nsub
    return np.array([F]), np.array([Z]), n_settle, n_down, dict(world_steps_per_s=round(steps / wall, 1), wall_s=round(wall, 1))


# ----------------------------------------------------------------------------- GPU backend (nworld materials)
def run_gpu(args, lat, mats):
    import mujoco
    import mujoco_warp as mjw
    from omakase.balls import BallState
    from omakase.ball_lattice import REAL_DIMS, REAL_MASS

    nw = len(mats)
    mjm = build(lat, args.timestep)
    bs = BallState(mjm, lat); bs.set_mass(mjm, REAL_MASS)
    mjd = mujoco.MjData(mjm); mujoco.mj_setConst(mjm, mjd)
    bs.place(mjd, lat.world((0, 0, REAL_DIMS[2] / 2 + 0.0003), 0.0))
    top = float((lat.pos[:, 2] + REAL_DIMS[2] / 2 + 0.0003 + lat.radii).max())
    zs, n_settle, n_down = schedule(top, args.fps, args.speed)
    jq = mjm.joint("disk_z").qposadr[0]
    mjd.qpos[jq] = zs[0]; mjd.ctrl[0] = zs[0]
    mujoco.mj_forward(mjm, mjd)
    m = mjw.put_model(mjm)
    try:
        d = mjw.put_data(mjm, mjd, nworld=nw, nconmax=args.ncon_world, njmax=args.nefc_world)
    except TypeError:
        d = mjw.put_data(mjm, mjd, nworld=nw)
    bc = bond_consts(lat, mats[0].w_face, mats[0].w_body)
    f32 = lambda a: wp.array(np.asarray(a, np.float32), dtype=float)
    i32 = lambda a: wp.array(np.asarray(a, np.int32), dtype=int)
    qadr, dadr = wp.array(bs.qadr.astype(np.int32), dtype=int), wp.array(bs.dadr.astype(np.int32), dtype=int)
    p0 = wp.array(bs.p0.astype(np.float32), dtype=wp.vec3)
    bi, bj, L0 = i32(lat.bonds[:, 0]), i32(lat.bonds[:, 1]), f32(lat.L0)
    ksw, Aw, mred = f32(bc["ksw"]), f32(bc["Aw"]), f32(bc["mred"])
    E, s0, s1, s2 = (f32([getattr(mt, k) for mt in mats]) for k in ("E", "sy0", "sy1", "sy2"))
    Lp = wp.array(np.tile(lat.L0.astype(np.float32), (nw, 1)), dtype=float)
    zarr = wp.array(np.array([zs[0]], np.float32), dtype=float)
    nsub = int(round(1 / args.fps / args.timestep))
    N, B, zeta, core = lat.N, len(lat.bonds), float(mats[0].zeta), float(lat.core)

    def one():
        wp.launch(set_ctrl, dim=nw, inputs=[d.ctrl, zarr])
        for _ in range(nsub):
            wp.launch(zero_balls, dim=(nw, N), inputs=[dadr, d.qfrc_applied])
            wp.launch(bonds_k, dim=(nw, B), inputs=[d.qpos, d.qvel, qadr, dadr, p0, bi, bj, L0, ksw, Aw, mred,
                                                   E, s0, s1, s2, zeta, core, Lp, d.qfrc_applied])
            mjw.step(m, d)

    graph = None
    if not args.no_graph:
        try:
            one()                                    # compile outside the capture (1 extra settle frame)
            with wp.ScopedCapture() as cap:
                one()
            graph = cap.graph
        except Exception as e:                        # noqa: BLE001
            print(f"graph capture failed ({type(e).__name__}: {e}); running without", flush=True)
    F, Z = [], []
    t0 = time.time()
    for k, z in enumerate(zs):
        zarr.assign(np.array([z], np.float32))
        if graph is not None:
            wp.capture_launch(graph)
        else:
            one()
        F.append(DISK_M * 9.81 - d.actuator_force.numpy()[:, 0].astype(float)); Z.append(d.qpos.numpy()[:, jq].astype(float))
        if k % 60 == 0:
            print(f"  frame {k}/{len(zs)} z {1000 * z:.2f} mm, F median {np.nanmedian(F[-1]):.3f} N, "
                  f"non-finite worlds {int((~np.isfinite(F[-1])).sum())}, {time.time() - t0:.0f} s", flush=True)
        if k > n_settle + n_down and np.all((F[-1] < DISK_W) | ~np.isfinite(F[-1])):
            break
    wall = time.time() - t0
    steps = len(F) * nsub * nw
    import subprocess
    try:
        mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=20).stdout.strip().replace(chr(10), " | ")
    except Exception:                                 # noqa: BLE001
        mem = None
    info = dict(world_steps_per_s=round(steps / wall, 1), wall_s=round(wall, 1), graph=graph is not None, gpu_mem=mem,
                nacon_end=int(d.nacon.numpy().max()) if hasattr(d, "nacon") else None)
    return np.array(F).T, np.array(Z).T, n_settle, n_down, info


# ----------------------------------------------------------------------------- search
def sample(rng, n, around=None, spread=0.35):
    out = []
    for _ in range(n):
        p = {}
        for k, (lo, hi) in SPACE.items():
            if around is None:
                p[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            else:
                c = around[rng.integers(len(around))][k]
                p[k] = float(np.clip(c * np.exp(rng.normal(0, spread)), lo, hi))
        out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--n", type=int, nargs=3, default=[6, 3, 3])
    ap.add_argument("--nigiri", type=float, nargs="+", default=None)
    ap.add_argument("--mat", default="results_balls/press_fit_notear.json", help="base material (and the check material)")
    ap.add_argument("--timestep", type=float, default=1 / 19200)
    ap.add_argument("--speed", type=float, default=0.002)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--nworld", type=int, default=1, help="materials per GPU run (1 = the base material only)")
    ap.add_argument("--rounds", type=int, default=0, help="0 = just run the base material (check)")
    ap.add_argument("--ncon-world", type=int, default=3000)
    ap.add_argument("--nefc-world", type=int, default=12000)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="skip the rounds already in <out>/runs.csv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import press_balls as pb
    from omakase.ball_lattice import BallMaterial
    out = ROOT / args.out if not os.path.isabs(args.out) else Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lat = lattice(args)
    base = BallMaterial()
    j = json.loads((ROOT / args.mat).read_text(encoding="utf-8"))
    base = replace(base, **{k: v for k, v in j.get("material", j).items() if k in asdict(base)})
    base = replace(base, st=1e12)
    real = pb.load_real()
    print(f"lattice {lat.N} balls, {len(lat.bonds)} bonds; dt {args.timestep:.3e}; backend {args.backend}", flush=True)
    rng = np.random.default_rng(args.seed)
    rows, curves = [], {}

    def evaluate(params, tag):
        mats = [replace(base, **p) for p in params]
        if args.backend == "cpu":
            F, Z, ns, nd, info = run_cpu(args, lat, mats[0])
        else:
            F, Z, ns, nd, info = run_gpu(args, lat, mats)
        print(f"{tag}: {len(mats)} materials, {info}", flush=True)
        for w, p in enumerate(params):
            res = analyse(F[w], Z[w], ns, nd)
            L, inf = pb.loss(res, real)
            rows.append(dict(round=tag, **p, loss=round(L, 4), **{k: (round(float(v), 4) if v is not None else None)
                                                                  for k, v in inf.items()}))
            if res.get("ok"):
                curves[f"{tag}_{w}"] = np.stack([np.interp(pb.GRID, res["delta_mm"], res["force_N"]), pb.GRID])
        return info

    def save(info):
        """after every round (the container can restart): runs.csv, press_fit.json, curves.npz"""
        rs = sorted(rows, key=lambda x: x["loss"])
        keys = list(dict.fromkeys(k for x in rs for k in x))
        with open(out / "runs.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=keys, restval=""); wr.writeheader(); wr.writerows(rs)
        best = rs[0]
        mat = replace(base, **{k: float(best[k]) for k in SPACE})
        (out / "press_fit.json").write_text(json.dumps(dict(material=asdict(mat), lattice=dict(
            nigiri=args.nigiri, n=args.n, balls=lat.N), timestep=args.timestep, speed=args.speed, best_row=best,
            last_run=info, real_set_mm=real["set_mm"]), indent=1), encoding="utf-8")
        np.savez_compressed(out / "curves.npz", **curves)
        print(f"saved: best loss {best['loss']} rmse {best.get('rmse_N')} set {best.get('set_mm')} -> {out / 'press_fit.json'}",
              flush=True)

    done = set()
    if args.resume and (out / "runs.csv").exists():
        with open(out / "runs.csv", encoding="utf-8") as f:
            for x in csv.DictReader(f):
                rows.append({k: (x[k] if k == "round" else (float(x[k]) if x[k] not in ("", "None") else None))
                             for k in x})
        done = {x["round"] for x in rows}
        if (out / "curves.npz").exists():
            curves.update(dict(np.load(out / "curves.npz")))
        print(f"resume: rounds already done {sorted(done)} ({len(rows)} runs)", flush=True)

    def run_round(params, tag):
        if tag in done:
            print(f"{tag}: done before, skipped", flush=True)
            return None
        info = evaluate(params, tag)
        save(info)
        return info

    p0 = {k: getattr(base, k) for k in SPACE}
    if args.rounds == 0:
        run_round([p0] * max(1, args.nworld if args.backend == "gpu" else 1), "check")
    else:
        run_round([p0] + sample(rng, args.nworld - 1), "r1")
        for r in range(2, args.rounds + 1):
            ok = sorted([x for x in rows if x["loss"] < 1e3], key=lambda x: x["loss"])
            top = ok[:max(4, len(ok) // 10)] or [p0]
            run_round(sample(rng, args.nworld, around=top, spread=0.35 / r), f"r{r}")
    for x in sorted(rows, key=lambda x: x["loss"])[:5]:
        print("  ", x, flush=True)

if __name__ == "__main__":
    main()

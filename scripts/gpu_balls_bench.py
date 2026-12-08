"""Batched GPU physics test for the ball sushi: many sushi in parallel on one GPU (mujoco_warp).

The question: can the ball-sushi simulation run as thousands of worlds at once on a GPU, and how
much faster is that than the CPU pool used by eval_balls.py?

  CUDA_VISIBLE_DEVICES=0 python scripts/gpu_balls_bench.py --mode press --nworld 1 64 256 1024 4096
  CUDA_VISIBLE_DEVICES=0 python scripts/gpu_balls_bench.py --mode grasp --nworld 1 64 256 1024

press  the virtual press test (54 balls + a kinematic disk). Bond forces (same law as
       omakase.balls.BondModel) run in a warp kernel, the rest in mujoco_warp. One world is checked
       against the CPU (ball positions and plastic compaction after the same loading), then the
       loop is timed for each nworld. Each world gets its own +-10 % material, like eval_balls.py.
grasp  the full grasp scene (robot, belt plates, pads, balls) held still at the start of an
       episode: raw physics throughput only, no controller (the controller is Python per world
       and would have to be rewritten as GPU code to use this).

Writes <out> (json). Only GPU 0 is used: CUDA_VISIBLE_DEVICES defaults to 0 here.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")     # server7: GPUs 1-3 belong to other people

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import warp as wp
import mujoco_warp as mjw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from omakase.balls import REAL_DIMS, REAL_MASS, BallLattice, BallMaterial, BallState, BondModel  # noqa: E402


# ----------------------------------------------------------------------------- warp kernels
@wp.kernel
def zero_balls(dadr: wp.array2d(dtype=int), qfrc: wp.array2d(dtype=float)):
    w, a = wp.tid()
    for ax in range(3):
        qfrc[w, dadr[a, ax]] = 0.0


@wp.kernel
def bond_forces(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float),
                qadr: wp.array2d(dtype=int), dadr: wp.array2d(dtype=int), p0: wp.array(dtype=wp.vec3),
                bi: wp.array(dtype=int), bj: wp.array(dtype=int), L0: wp.array(dtype=float),
                k: wp.array(dtype=float), fy0: wp.array(dtype=float), fy1: wp.array(dtype=float),
                fy2: wp.array(dtype=float), ft: wp.array(dtype=float), c: wp.array(dtype=float),
                ks: wp.array(dtype=float), ys: wp.array(dtype=float), ts: wp.array(dtype=float),
                Lp: wp.array2d(dtype=float), alive: wp.array2d(dtype=int), nbroken: wp.array(dtype=int),
                qfrc: wp.array2d(dtype=float)):
    """one thread per (world, bond): elastoplastic bond with compressive yield + hardening and
    tensile break, as BondModel.forces"""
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
    kk = k[b] * ks[w]
    fy = (fy0[b] + fy1[b] * ep + fy2[b] * ep * ep) * ys[w]
    f = kk * (L - lp)
    if f < -fy:
        Lp[w, b] = L + fy / kk
        f = -fy
    al = alive[w, b]
    if al == 1:
        if f > ft[b] * ts[w]:
            alive[w, b] = 0
            al = 0
            wp.atomic_add(nbroken, w, 1)
    f = (f + c[b] * wp.sqrt(ks[w]) * wp.dot(vj - vi, u)) * float(al)
    F = f * u
    for ax in range(3):
        wp.atomic_add(qfrc, w, dadr[i, ax], F[ax])
        wp.atomic_sub(qfrc, w, dadr[j, ax], F[ax])


@wp.kernel
def set_mocap_z(mpos: wp.array2d(dtype=wp.vec3), idx: int, z: wp.array(dtype=float)):
    w = wp.tid()
    mpos[w, idx] = wp.vec3(0.0, 0.0, z[w])


# ----------------------------------------------------------------------------- batched bonds
class GpuBonds:
    def __init__(self, lat: BallLattice, bs: BallState, mat: BallMaterial, nworld: int, vary=0.10, seed=0):
        cpu = BondModel(lat, mat, REAL_MASS / lat.N)
        f32 = lambda a: wp.array(np.asarray(a, np.float32), dtype=float)
        i32 = lambda a: wp.array(np.asarray(a, np.int32), dtype=int)
        self.nworld, self.B, self.N = nworld, len(lat.bonds), lat.N
        self.qadr = wp.array(bs.qadr.astype(np.int32), dtype=int)
        self.dadr = wp.array(bs.dadr.astype(np.int32), dtype=int)
        self.p0 = wp.array(bs.p0.astype(np.float32), dtype=wp.vec3)
        self.bi, self.bj = i32(lat.bonds[:, 0]), i32(lat.bonds[:, 1])
        self.L0, self.k, self.ft, self.c = f32(lat.L0), f32(cpu.k), f32(cpu.ft), f32(cpu.c)
        self.fy0, self.fy1, self.fy2 = (f32(v) for v in cpu.fy)
        rng = np.random.default_rng(seed)
        u = rng.uniform(1 - vary, 1 + vary, (3, nworld)).astype(np.float32)
        u[:, 0] = 1.0                                    # world 0 = nominal (CPU check)
        self.scales = u
        self.ks, self.ys, self.ts = f32(u[0]), f32(u[1]), f32(u[2])
        self.Lp = wp.array(np.tile(lat.L0.astype(np.float32), (nworld, 1)), dtype=float)
        self.alive = wp.array(np.ones((nworld, self.B), np.int32), dtype=int)
        self.nbroken = wp.zeros(nworld, dtype=int)

    def launch(self, d):
        wp.launch(zero_balls, dim=(self.nworld, self.N), inputs=[self.dadr, d.qfrc_applied])
        wp.launch(bond_forces, dim=(self.nworld, self.B),
                  inputs=[d.qpos, d.qvel, self.qadr, self.dadr, self.p0, self.bi, self.bj, self.L0, self.k,
                          self.fy0, self.fy1, self.fy2, self.ft, self.c, self.ks, self.ys, self.ts,
                          self.Lp, self.alive, self.nbroken, d.qfrc_applied])


def _put_data(mjm, mjd, nworld, ncon_world, nefc_world):
    """mujoco_warp's put_data; nconmax / njmax meaning changed between versions (total vs per
    world) - give generous totals and per-world values"""
    # mujoco_warp 3.12.0 (server7): nconmax and njmax are both PER WORLD (naconmax would be the total)
    try:
        return mjw.put_data(mjm, mjd, nworld=nworld, nconmax=ncon_world, njmax=nefc_world)
    except TypeError:
        return mjw.put_data(mjm, mjd, nworld=nworld)


def make_runner(m, d, bonds, nsub, use_graph=True, mocap=None):
    """returns run(n_control_steps, z_per_step=None): nsub x (bonds + mjw.step) per control step,
    CUDA-graph captured when possible"""
    def one():
        if mocap is not None:
            wp.launch(set_mocap_z, dim=bonds.nworld, inputs=[d.mocap_pos, mocap[0], mocap[1]])
        for _ in range(nsub):
            bonds.launch(d)
            mjw.step(m, d)

    graph = None
    if use_graph:
        try:
            one()                                         # compile kernels outside the capture
            with wp.ScopedCapture() as cap:
                one()
            graph = cap.graph
        except Exception as e:                            # noqa: BLE001
            print(f"  graph capture failed ({type(e).__name__}: {e}); running without", flush=True)

    def run(n, z_fn=None):
        for s in range(n):
            if z_fn is not None and mocap is not None:
                mocap[1].assign(np.full(bonds.nworld, z_fn(s), np.float32))
            if graph is not None:
                wp.capture_launch(graph)
            else:
                one()
        wp.synchronize()
    return run, graph is not None


# ----------------------------------------------------------------------------- press mode
def press_mode(args, mat):
    import press_balls as pb
    lat = BallLattice(tuple(args.balls), REAL_DIMS)
    mjm = pb.build(lat, args.timestep)
    bs = BallState(mjm, lat)
    bs.set_mass(mjm, REAL_MASS)
    mjd = mujoco.MjData(mjm)
    mujoco.mj_setConst(mjm, mjd)
    bs.place(mjd, lat.world((0, 0, REAL_DIMS[2] / 2 + 0.0003), 0.0))
    disk_mocap = int(mjm.body("disk").mocapid[0])
    mujoco.mj_forward(mjm, mjd)
    nsub = int(round(1 / args.fps / args.timestep))
    top0 = float(bs.P(mjd)[:, 2].max() + lat.r)
    z_start = top0 + 0.001 + 0.003                      # disk centre (half thickness 3 mm)
    n_settle = int(0.2 * args.fps)
    n_load = int(args.load_s * args.fps)
    z_fn = lambda s: z_start if s < n_settle else z_start - args.speed * (s - n_settle + 1) / args.fps
    out = dict(mode="press", balls=lat.N, bonds=len(lat.bonds), timestep=args.timestep, nsub=nsub,
               load_s=args.load_s, speed_mm_s=1000 * args.speed, material=mat.__dict__)

    # --- CPU reference, same loop (numpy bonds + mujoco), and its speed
    d = mujoco.MjData(mjm); d.qpos[:] = mjd.qpos; d.qvel[:] = 0
    bonds = BondModel(lat, mat, REAL_MASS / lat.N)
    t0 = time.time()
    for s in range(n_settle + n_load):
        d.mocap_pos[disk_mocap] = (0, 0, z_fn(s))
        for _ in range(nsub):
            bs.apply(d, bonds.forces(bs.P(d), bs.V(d)))
            mujoco.mj_step(mjm, d)
    cpu_wall = time.time() - t0
    P_cpu, Lp_cpu = bs.P(d), bonds.Lp.copy()
    steps = (n_settle + n_load) * nsub
    out["cpu"] = dict(world_steps_per_s=round(steps / cpu_wall, 1), wall_s=round(cpu_wall, 2),
                      compaction_mm_sum=round(1000 * float((lat.L0 - Lp_cpu).sum()), 3))
    print(f"CPU 1 core: {steps / cpu_wall:.0f} world-steps/s", flush=True)

    # --- GPU
    m = mjw.put_model(mjm)
    out["gpu"] = {}
    for nw in args.nworld:
        mjd.mocap_pos[disk_mocap] = (0, 0, z_start)
        try:
            d = _put_data(mjm, mjd, nw, ncon_world=args.ncon_world, nefc_world=args.nefc_world)
            gb = GpuBonds(lat, bs, mat, nw, vary=0.10, seed=1)
            zarr = wp.array(np.full(nw, z_start, np.float32), dtype=float)
            # warm-up / capture advance the worlds 1-2 control steps at rest: fine for timing;
            # the CPU check below uses a fresh world without capture
            run, graphed = make_runner(m, d, gb, nsub, use_graph=not args.no_graph, mocap=(disk_mocap, zarr))
            wp.synchronize()
            t0 = time.time()
            run(n_settle + n_load, z_fn)
            wall = time.time() - t0
            ws = (n_settle + n_load) * nsub * nw / wall
            q = d.qpos.numpy()
            finite = bool(np.isfinite(q).all())
            bad = ~np.isfinite(q).all(1)                 # per-world check
            nonfinite_worlds = int(bad.sum())
            bad_idx = np.flatnonzero(bad)[:20].tolist()
            ncon_peak = int(d.nacon.numpy().max()) if hasattr(d, "nacon") else None   # total over worlds (3.12)
            nefc_peak = int(d.nefc.numpy().max()) if hasattr(d, "nefc") else None
            Lp = gb.Lp.numpy()
            comp = (lat.L0[None, :] - Lp).sum(1) * 1000
            res = dict(graph=graphed, wall_s=round(wall, 2), world_steps_per_s=round(ws, 1),
                       speedup_vs_1_cpu_core=round(ws / out["cpu"]["world_steps_per_s"], 1),
                       finite=finite, nonfinite_worlds=nonfinite_worlds, nonfinite_idx_first20=bad_idx,
                       nacon_end_total=ncon_peak, nacon_capacity=args.ncon_world * nw, nefc_end_max_world=nefc_peak,
                       scales_of_bad=gb.scales[:, bad].T[:5].round(3).tolist(),
                       ncon_world=args.ncon_world, nefc_world=args.nefc_world,
                       broken_bonds_mean=float(gb.nbroken.numpy().mean()),
                       compaction_mm_sum_mean=round(float(comp.mean()), 3),
                       compaction_mm_sum_sd=round(float(comp.std()), 3))
        except Exception as e:                            # noqa: BLE001
            res = dict(error=f"{type(e).__name__}: {e}")
        out["gpu"][str(nw)] = res
        print(f"GPU nworld={nw}: {res}", flush=True)

    # --- correctness: one world from the same start, no graph warm-up, compared with the CPU run
    try:
        mjd.mocap_pos[disk_mocap] = (0, 0, z_start)
        d = _put_data(mjm, mjd, 1, ncon_world=64, nefc_world=256)
        gb = GpuBonds(lat, bs, mat, 1, vary=0.0)
        zarr = wp.array(np.full(1, z_start, np.float32), dtype=float)
        for s in range(n_settle + n_load):
            zarr.assign(np.full(1, z_fn(s), np.float32))
            wp.launch(set_mocap_z, dim=1, inputs=[d.mocap_pos, disk_mocap, zarr])
            for _ in range(nsub):
                gb.launch(d)
                mjw.step(m, d)
        wp.synchronize()
        P_gpu = bs.p0 + d.qpos.numpy()[0][bs.qadr]
        Lp_gpu = gb.Lp.numpy()[0]
        out["check"] = dict(
            max_ball_pos_diff_mm=round(1000 * float(np.abs(P_gpu - P_cpu).max()), 4),
            mean_ball_pos_diff_mm=round(1000 * float(np.linalg.norm(P_gpu - P_cpu, axis=1).mean()), 4),
            compaction_mm_sum_cpu=round(1000 * float((lat.L0 - Lp_cpu).sum()), 3),
            compaction_mm_sum_gpu=round(1000 * float((lat.L0 - Lp_gpu).sum()), 3),
            top_drop_mm_cpu=round(1000 * (top0 - float(P_cpu[:, 2].max() + lat.r)), 3),
            top_drop_mm_gpu=round(1000 * (top0 - float(P_gpu[:, 2].max() + lat.r)), 3))
    except Exception as e:                                # noqa: BLE001
        out["check"] = dict(error=f"{type(e).__name__}: {e}")
    print("check:", out["check"], flush=True)
    return out


# ----------------------------------------------------------------------------- grasp mode
def grasp_mode(args, mat):
    import eval_fragile as ev
    from omakase.balls import BallSushiEnv
    from omakase.fragile import FragileParams
    from omakase.grasp import ForceRule, GraspController
    env = BallSushiEnv(pad="spring", mat=mat, n=tuple(args.balls), timestep=args.timestep)
    ctl = GraspController(env, ForceRule(0.5, 0.010))
    env.home_q = ctl.home_q()
    cfg = ev.episode_cfg(50002, 0.10)
    env.reset(cfg, FragileParams.sample(np.random.default_rng(50002 + 11), t=0.5))
    mjm, mjd = env.model, env.data
    nsub = env.n_sub
    noslip_orig = int(mjm.opt.noslip_iterations)
    mjm.opt.noslip_iterations = 0          # mujoco_warp 3.12: "noslip solver not implemented"; CPU and GPU same physics
    out = dict(mode="grasp", balls=env.lat.N, nq=mjm.nq, nv=mjm.nv, ngeom=mjm.ngeom, nsub=nsub,
               timestep=mjm.opt.timestep, noslip=int(mjm.opt.noslip_iterations), noslip_scene=noslip_orig)
    # CPU: the same scene, held still (no controller), bonds in numpy
    d = mujoco.MjData(mjm); d.qpos[:] = mjd.qpos; d.qvel[:] = mjd.qvel; d.ctrl[:] = mjd.ctrl
    d.mocap_pos[:] = mjd.mocap_pos; d.mocap_quat[:] = mjd.mocap_quat
    n_ctl = int(args.load_s * 30)
    t0 = time.time()
    for _ in range(n_ctl):
        for _ in range(nsub):
            env.bs.apply(d, env.bonds.forces(env.bs.P(d), env.bs.V(d)))
            mujoco.mj_step(mjm, d)
    cpu_wall = time.time() - t0
    out["cpu"] = dict(world_steps_per_s=round(n_ctl * nsub / cpu_wall, 1), ncon_end=int(d.ncon), nefc_end=int(d.nefc))
    out["cpu"]["loadavg_1_5_15"] = [round(x, 1) for x in os.getloadavg()]   # machine load while timing
    print(f"CPU 1 core: {out['cpu']}", flush=True)
    try:
        m = mjw.put_model(mjm)
    except Exception as e:                                # noqa: BLE001
        out["put_model_error"] = f"{type(e).__name__}: {e}"
        print(out["put_model_error"]); return out
    out["gpu"] = {}
    for nw in args.nworld:
        try:
            d = _put_data(mjm, mjd, nw, ncon_world=max(128, 3 * int(mjd.ncon) + 32),
                          nefc_world=max(512, 4 * int(mjd.nefc) + 64))
            gb = GpuBonds(env.lat, env.bs, env.mat, nw, vary=0.10, seed=1)
            run, graphed = make_runner(m, d, gb, nsub, use_graph=not args.no_graph)
            t0 = time.time()
            run(n_ctl)
            wall = time.time() - t0
            ws = n_ctl * nsub * nw / wall
            res = dict(graph=graphed, wall_s=round(wall, 2), world_steps_per_s=round(ws, 1),
                       speedup_vs_1_cpu_core=round(ws / out["cpu"]["world_steps_per_s"], 1),
                       finite=bool(np.isfinite(d.qpos.numpy()).all()))
        except Exception as e:                            # noqa: BLE001
            res = dict(error=f"{type(e).__name__}: {e}")
        out["gpu"][str(nw)] = res
        print(f"GPU nworld={nw}: {res}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["press", "grasp"], default="press")
    ap.add_argument("--nworld", type=int, nargs="+", default=[1, 64, 256, 1024, 4096])
    ap.add_argument("--mat", default=str(ROOT / "results_balls" / "press_fit.json"))
    ap.add_argument("--balls", type=int, nargs=3, default=[6, 3, 3])
    ap.add_argument("--timestep", type=float, default=1 / 4800)
    ap.add_argument("--fps", type=float, default=60)
    ap.add_argument("--speed", type=float, default=0.002)
    ap.add_argument("--load-s", type=float, default=2.0, help="simulated seconds of loading to time / compare")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--ncon-world", type=int, default=64, help="press mode: contacts per world (put_data nconmax)")
    ap.add_argument("--nefc-world", type=int, default=256, help="press mode: constraints per world (put_data njmax)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from dataclasses import asdict, replace
    mat = BallMaterial()
    if args.mat and Path(args.mat).exists():
        j = json.loads(Path(args.mat).read_text(encoding="utf-8"))
        mat = replace(mat, **{k: v for k, v in j.get("material", j).items() if k in asdict(mat)})
    else:
        print(f"no {args.mat}: default material")
    wp.init()
    dev = wp.get_device()
    print(f"warp {wp.config.version}, device {dev} ({getattr(dev, 'name', '')}), "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    out = press_mode(args, mat) if args.mode == "press" else grasp_mode(args, mat)
    out.update(device=str(dev), device_name=getattr(dev, "name", ""), warp=wp.config.version,
               mujoco=mujoco.__version__, mujoco_warp=getattr(mjw, "__version__", "?"))
    path = Path(args.out or ROOT / "results_balls" / f"gpu_bench_{args.mode}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()

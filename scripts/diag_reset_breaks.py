"""Diagnose why every ball-sushi episode starts with broken bonds (eval: bonds_broken > 0 in all
5100 episodes). Records each tensile break during reset + the first steps of an episode: time,
bond, which balls (lattice index), what those balls touch, and the largest tension seen.

  PYTHONPATH=$PWD:$PWD/scripts python scripts/diag_reset_breaks.py --seeds 50000 50001 50002
"""
from __future__ import annotations

import argparse

import mujoco
import numpy as np

import eval_balls as eb
import eval_fragile as ev
from omakase.fragile import FragileParams
from omakase.grasp import GraspController, PadSensor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[50000, 50001, 50002])
    ap.add_argument("--speed", type=float, default=0.10)
    ap.add_argument("--mat", default="results_balls/press_fit.json")
    ap.add_argument("--steps", type=int, default=0, help="also run this many control steps of group C F=0.5 N")
    a = ap.parse_args()
    env = eb._env("spring", a.mat, (6, 3, 3), 1 / 4800, 3.0)
    lat, bonds, m, d = env.lat, env.bonds, env.model, env.data
    ijk = np.rint(lat.pos / lat.d + (np.array(lat.n) - 1) / 2).astype(int)
    log = []
    orig = bonds.forces

    def forces(P, V):
        nb0, alive0 = bonds.n_broken, bonds.alive.copy()
        dv = P[bonds.j] - P[bonds.i]
        L = np.sqrt((dv * dv).sum(1))
        f = bonds.k * (L - bonds.Lp)
        out = orig(P, V)
        if bonds.n_broken > nb0:
            for b in np.flatnonzero(alive0 & ~bonds.alive):
                log.append(dict(t=d.time, bond=int(b), i=int(bonds.i[b]), j=int(bonds.j[b]), kind=int(lat.kind[b]),
                                f=float(f[b]), ft=float(bonds.ft[b]), L=float(L[b]), L0=float(lat.L0[b])))
        forces.fmax = max(getattr(forces, "fmax", 0.0), float((f / bonds.ft).max()))
        return out
    bonds.forces = forces

    def touching(a_ball):
        g = env.bs.geom[a_ball]
        names = []
        for c in d.contact[:d.ncon]:
            if c.geom1 == g or c.geom2 == g:
                o = c.geom2 if c.geom1 == g else c.geom1
                names.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, o) or f"geom{o}")
        return names

    print(f"lattice n={lat.n} d={np.round(1000 * lat.d, 2)} mm r={1000 * lat.r:.2f} mm; "
          f"ball dof adr of ball 0 = {env.bs.dadr[0]}; timestep {m.opt.timestep:.6g}")
    for seed in a.seeds:
        log.clear(); forces.fmax = 0.0
        ctl = GraspController(env, next(s for s in eb.settings("C") if s[1] == "F=0.5N,v=10mm/s")[2](), pad=PadSensor())
        if not hasattr(env, "_home_done"):
            env.home_q = ctl.home_q(); env._home_done = True
        cfg = ev.episode_cfg(seed, a.speed)
        fp = FragileParams.sample(np.random.default_rng(seed + 11), t=0.5)
        env.reset(cfg, fp)
        n_reset, fmax_reset = bonds.n_broken, forces.fmax
        P = env.bs.P(d)
        print(f"\nseed {seed}: broken during reset {n_reset}, max tension/ft during reset {fmax_reset:.2f}; "
              f"sushi z range {1000 * P[:, 2].min():.1f}-{1000 * P[:, 2].max():.1f} mm, "
              f"track height {1000 * env.scene.track.height:.1f} mm")
        for e in log:
            print(f"  t={e['t']:.4f}s bond {e['bond']} kind {e['kind']} balls {e['i']}{tuple(ijk[e['i']])}-"
                  f"{e['j']}{tuple(ijk[e['j']])} f={e['f']:.3f}N ft={e['ft']:.3f}N L/L0={e['L'] / e['L0']:.3f} "
                  f"dof {env.bs.dadr[e['i']][0]},{env.bs.dadr[e['j']][0]}")
        bad = sorted({x for e in log for x in (e["i"], e["j"])})
        for b in bad:
            print(f"  ball {b}{tuple(ijk[b])} at {np.round(1000 * P[b], 1)} mm touches {touching(b)}")
        if a.steps:
            ctl.reset(np.random.default_rng(seed + 23)); log.clear()
            for _ in range(a.steps):
                env.step(ctl.act())
            print(f"  after {a.steps} control steps: broken {bonds.n_broken} (new {len(log)}), first at "
                  f"{[round(e['t'], 3) for e in log[:5]]}")


if __name__ == "__main__":
    main()

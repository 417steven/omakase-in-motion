"""Does tensile yield bring the permanent set up without losing the force? (2026-12-10)
Press runs (press_balls.run_press) of one material at several tensile yields, in parallel.
  python scripts/syt_probe.py --nigiri ... --timestep ... --E 353000 --sy0 20 --sy1 ... --sy2 ... --syt 1e12 300 1000 3000"""
import argparse, json, multiprocessing as mp, sys, time
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))


def one(a):
    import press_balls as pb
    from omakase.ball_lattice import BallMaterial
    mat, n, dt = a
    t0 = time.time()
    res = pb.run_press(replace(BallMaterial(), **mat), n, dt)
    L, info = pb.loss(res, pb.load_real())
    f13 = float(np.interp(13.0, res["delta_mm"], res["force_N"])) if res.get("ok") else None
    return dict(syt=mat["syt"], loss=L, F13=f13, set=info.get("set_mm"), rmse=info.get("rmse_N"), sec=round(time.time() - t0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nigiri", type=float, nargs="+", required=True)
    ap.add_argument("--timestep", type=float, required=True)
    for k in ("E", "sy0", "sy1", "sy2"):
        ap.add_argument(f"--{k}", type=float, required=True)
    ap.add_argument("--syt", type=float, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = ["nigiri", *a.nigiri[:4], int(a.nigiri[4]), *a.nigiri[5:]]
    jobs = [(dict(E=a.E, sy0=a.sy0, sy1=a.sy1, sy2=a.sy2, st=1e12, syt=t), n, a.timestep) for t in a.syt]
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        out = pool.map(one, jobs)
    for r in out:
        print(r, flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")

"""Why is a press run slow? (2026-12-09) Runs press_balls.run_press and prints every 10th frame:
phase, compression, force, contacts, constraint rows, solver iterations, max ball speed, min bond
L/L0, wall seconds per frame.
  python scripts/press_diag.py --nigiri 2.5 4 20 -3 1 0 1.2 0 3.0 3.0 3.5 3.75 --timestep 0.0000520833
"""
import argparse, json, sys, time
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import press_balls as pb
from omakase.ball_lattice import BallMaterial

ap = argparse.ArgumentParser()
ap.add_argument("--nigiri", type=float, nargs="+", required=True)
ap.add_argument("--timestep", type=float, default=1 / 19200)
ap.add_argument("--mat", default="results_balls/press_fit_notear.json")
a = ap.parse_args()
mat = BallMaterial()
j = json.loads(Path(a.mat).read_text(encoding="utf-8"))
mat = replace(mat, **{k: v for k, v in j.get("material", j).items() if k in asdict(mat)})
n = ["nigiri", *a.nigiri[:4], int(a.nigiri[4]), *a.nigiri[5:]]
st = dict(k=0, t=time.time())


def cb(phase, delta, f, m, d, bonds):
    st["k"] += 1
    if st["k"] % 10:
        return
    now = time.time()
    v = float(np.nanmax(np.abs(d.qvel))) if m.nv else 0.0
    print(f"{st['k']:4d} {phase:6s} d {('%.2f' % delta) if delta is not None else '  - '} mm F {f:6.2f} N "
          f"ncon {d.ncon:5d} nefc {d.nefc:6d} iter {int(d.solver_niter[0]):3d} |v|max {v:.3g} "
          f"minL/L0 {getattr(bonds, 'min_ratio', float('nan')):.3f} {(now - st['t']) / 10:.2f} s/frame", flush=True)
    st["t"] = now


t0 = time.time()
res = pb.run_press(mat, n, a.timestep, on_frame=cb)
print("done", round(time.time() - t0, 1), "s ok", res.get("ok"), "set", res.get("set_mm"), flush=True)

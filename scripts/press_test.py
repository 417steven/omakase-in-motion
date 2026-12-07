"""Virtual press test for the split sushi (plan W2, calibration step 1 + 'done' criteria).

Two kinematic plates squeeze one sushi across its width at a slow constant speed. We read the
plate force and the plate-measured compression, fit the stiffness and compare it with k_whole,
and check that the break flag trips at break_ratio * width. A rest test checks that the sushi
does not sag or jitter on its own.

  python scripts/press_test.py               # 5 tightness values, prints a table
  python scripts/press_test.py --csv out.csv
"""
from __future__ import annotations

import argparse
import csv
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from omakase.fragile import SUSHI_H, T_GRID, FragileParams, apply_sushi_params
from omakase.scene import SceneCfg, _fmt, _split_sushi, _sub


def build(cfg: SceneCfg) -> mujoco.MjModel:
    root = ET.Element("mujoco", model="press_test")
    _sub(root, "option", timestep=cfg.timestep, integrator="implicitfast", cone="elliptic",
         impratio="10", noslip_iterations="3")
    wb = _sub(root, "worldbody")
    _sub(wb, "geom", name="floor", type="plane", size="0.2 0.2 0.01", friction="0.9 0.01 0.001")
    s = _sub(wb, "body", name="sushi", pos=_fmt(0, 0, SUSHI_H / 2 + 0.0005))
    _sub(s, "freejoint", name="sushi_free")
    _split_sushi(s, cfg)
    for side in ("l", "r"):
        b = _sub(wb, "body", name=f"plate_{side}", mocap="true", pos="0 0 0.5")
        # same contact parameters as the fragile-scene pads, 10 x 20 mm face like the plan's pad
        _sub(b, "geom", name=f"plate_{side}", type="box", size="0.005 0.0025 0.010", friction="0.1 0.02 0.001",
             condim="4", solref=f"{cfg.contact_timeconst:g} 1", solimp="0.95 0.99 0.0005")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def press(fp: FragileParams, cfg: SceneCfg, speed=0.001, fps=30):
    m = build(cfg)
    apply_sushi_params(m, fp)
    d = mujoco.MjData(m)
    mujoco.mj_setConst(m, d)
    jq = m.joint("sushi_squeeze").qposadr[0]
    gp = {s: m.geom(f"plate_{s}").id for s in "lr"}
    sushi_geoms = {m.geom("rice").id, m.geom("rice_b").id}
    mid = {s: m.body(f"plate_{s}").mocapid[0] for s in "lr"}
    nsub = int(round(1 / fps / m.opt.timestep))
    zc = SUSHI_H / 2

    # rest test: 1 s on the floor, nothing touching it
    mujoco.mj_forward(m, d)
    vmax, q0 = 0.0, None
    for i in range(fps):
        for _ in range(nsub):
            mujoco.mj_step(m, d)
        if i == fps // 2:
            q0 = d.qpos[jq]
        if i >= fps // 2:
            vmax = max(vmax, float(np.abs(d.qvel[:3]).max()))
    rest_drift = abs(float(d.qpos[jq] - q0))
    yc = float(0.5 * (d.geom_xpos[m.geom("rice").id][1] + d.geom_xpos[m.geom("rice_b").id][1]))
    xc = float(d.qpos[0])

    # squeeze: plate faces start 1 mm away from each side and close at `speed` each... total speed
    gap = fp.width + 0.002
    rows, broke_at = [], None
    c6 = np.zeros(6)
    while True:
        gap -= speed / fps
        for s, sgn in (("l", 1), ("r", -1)):
            d.mocap_pos[mid[s]] = (xc, yc + sgn * (gap / 2 + 0.0025), zc)
        for _ in range(nsub):
            mujoco.mj_step(m, d)
        f = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 == gp["l"] and c.geom2 in sushi_geoms) or (c.geom2 == gp["l"] and c.geom1 in sushi_geoms):
                mujoco.mj_contactForce(m, d, i, c6)
                f += abs(c6[0])
        comp_plates = fp.width - gap
        comp_joint = -float(d.qpos[jq])
        if broke_at is None and comp_joint > fp.break_comp:
            broke_at = comp_plates
        rows.append((comp_plates, comp_joint, f))
        if comp_plates > 1.3 * fp.break_comp:
            break
    a = np.array(rows)
    sel = (a[:, 0] > 0.1 * fp.break_comp) & (a[:, 0] < 0.9 * fp.break_comp) & (a[:, 2] > 0)
    k_meas = float(np.polyfit(a[sel, 0], a[sel, 2], 1)[0]) if sel.sum() > 3 else float("nan")
    pen = float(np.median(a[sel, 0] - a[sel, 1])) if sel.sum() else float("nan")
    return dict(t=fp.t, k_set=fp.k_whole, k_meas=k_meas, k_ratio=k_meas / fp.k_whole,
                break_set_mm=1000 * fp.break_comp, break_meas_mm=None if broke_at is None else 1000 * broke_at,
                penetration_mm=1000 * pen, rest_vmax_mm_s=1000 * vmax, rest_drift_mm=1000 * rest_drift,
                force_at_break_N=float(np.interp(fp.break_comp, a[:, 0], a[:, 2])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=0.001, help="plate closing speed, m/s (total)")
    ap.add_argument("--timestep", type=float, default=1 / 1200)
    ap.add_argument("--timeconst", type=float, default=0.004)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()
    cfg = SceneCfg(timestep=args.timestep, sushi_model="split", pad="rigid", contact_timeconst=args.timeconst)
    out = []
    for t in T_GRID:
        fp = FragileParams.sample(np.random.default_rng(args.seed), t=t)
        fp.width, fp.mu = 0.023, 0.55
        r = press(fp, cfg, speed=args.speed)
        out.append(r)
        print("t={t:.1f}  k set {k_set:6.0f}  meas {k_meas:6.0f} N/m ({k_ratio:5.2f}x)  "
              "break set {break_set_mm:4.2f} meas {break_meas_mm:4.2f} mm  F@break {force_at_break_N:4.2f} N  "
              "contact pen {penetration_mm:5.3f} mm  rest v {rest_vmax_mm_s:5.2f} mm/s drift {rest_drift_mm:6.4f} mm"
              .format(**r))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader(); w.writerows(out)


if __name__ == "__main__":
    main()

"""How precise does a learned gripper command have to be? Reads the D / F demo datasets (LeRobot v3
parquet) and reports, per demo, where the demonstrator's gripper command stopped closing and how
much it moved while holding; and the true contact force at that time.

  python scripts/analyze_demos.py data/balls_D data/balls_F
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    for root in sys.argv[1:]:
        info = json.loads((Path(root) / "meta" / "info.json").read_text())
        anames = info["features"]["action"]["names"]
        snames = info["features"]["observation.state"]["names"]
        gi = anames.index("gripper") if "gripper" in anames else anames.index("gripper.pos")
        df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{root}/data/*/*.parquet"))])
        A = np.stack(df["action"].values); S = np.stack(df["observation.state"].values)
        F = np.stack(df["observation.grip_force"].values).reshape(len(df), -1)[:, 0]   # stored as a scalar per row
        ep = df["episode_index"].values
        oi = snames.index("opening_mm_t-0")
        stop, hold_sd, hold_rng, f_hold, open_hold, n_hold = [], [], [], [], [], []
        for e in np.unique(ep):
            g = A[ep == e, gi]; f = F[ep == e]; op = S[ep == e, oi]
            gmax = g.max()
            hold = np.flatnonzero(g >= gmax - 0.5)          # steps at (within 0.5 of) the closed command
            seg = g[hold[0]:hold[-1] + 1]
            stop.append(gmax); hold_sd.append(seg.std()); hold_rng.append(seg.max() - seg.min())
            n_hold.append(len(seg)); f_hold.append(np.median(f[hold[0]:hold[-1] + 1]))
            open_hold.append(np.median(op[hold[0]:hold[-1] + 1]))
        stop = np.array(stop)
        print(f"\n== {root}: {len(stop)} demos, {len(df)} frames; gripper action index {gi} ({anames[gi]})")
        print(f"  gripper command where closing stopped: median {np.median(stop):.2f}, p5-p95 "
              f"{np.percentile(stop, 5):.2f}-{np.percentile(stop, 95):.2f}, sd {stop.std():.2f} (units of 100 = full stroke)")
        print(f"  while holding: steps median {np.median(n_hold):.0f}; command sd median {np.median(hold_sd):.3f}, "
              f"range median {np.median(hold_rng):.3f}")
        print(f"  true contact force while holding: median {np.median(f_hold):.3f} N, p5 {np.percentile(f_hold, 5):.3f}")
        print(f"  opening while holding (state): median {np.median(open_hold):.2f} mm, sd {np.std(open_hold):.2f}")
        print(f"  action range over all frames: {A[:, gi].min():.2f} .. {A[:, gi].max():.2f}")


if __name__ == "__main__":
    main()

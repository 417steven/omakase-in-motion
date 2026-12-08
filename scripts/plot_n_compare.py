"""Same grasp settings with two ball counts (deformation only: no 夾散 rule): an arrow per setting
from the coarse lattice to the fine one, in the success vs permanent-set plane.

  python scripts/plot_n_compare.py results_balls/eval_notear_dt9600/episodes.csv:"54 顆" \
      results_balls/eval_notear_n200/episodes.csv:"200 顆" --out results_balls/eval_notear_n200/balls_fig8_54_vs_200.png
"""
from __future__ import annotations

import argparse

import numpy as np

from balls_rescore import read, reclassify
from plot_fragile import INK, INK2, REF, SERIES, plt

COL = {"A": SERIES[0], "B": SERIES[1], "C": SERIES[2], "teacher": REF}
SHORT = {"A": "A", "B": "B", "C": "C", "teacher": "老師"}


def point(rows):
    ok = [r for r in rows if reclassify(r, None, False) == ""]
    ps = [float(r["perm_set_mm"]) for r in ok]
    return 100 * len(ok) / len(rows), float(np.median(ps)) if ps else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("coarse"); ap.add_argument("fine")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (pc, lc), (pf, lf) = (s.partition(":")[::2] for s in (a.coarse, a.fine))
    rc, rf = read(pc), read(pf)
    keys = sorted({(r["group"], r["setting"]) for r in rf}, key=lambda k: ("ABCt".index(k[0][0]), k[1]))
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    for g, s in keys:
        y0, x0 = point([r for r in rc if r["group"] == g and r["setting"] == s])
        y1, x1 = point([r for r in rf if r["group"] == g and r["setting"] == s])
        c = COL[g]
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6, alpha=0.85))
        ax.plot([x0], [y0], "o", mfc="white", mec=c, mew=1.8, ms=8)
        ax.plot([x1], [y1], "o", color=c, ms=8)
        name = SHORT[g] + ("" if g == "teacher" else " " + s.replace(",v=10mm/s", ""))
        ax.annotate(name, (x0, y0), xytext=(-8, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=9, color=c)
    ax.plot([], [], "o", mfc="white", mec=INK2, mew=1.8, ms=8, label=lc)
    ax.plot([], [], "o", color=INK2, ms=8, label=lf)
    ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    ax.set_xlabel("成功回合放下後的永久寬度變形（mm，中位數）")
    ax.set_ylabel("成功率（%，放進盤子就算）")
    ax.set_ylim(0, 100); ax.set_xlim(1, 5.5)
    ax.set_title(f"同樣的夾法，{lc} → {lf}（壽司不會斷，步長 1/9600 秒）", loc="left", fontsize=12, color=INK, pad=22)
    ax.text(0, 1.02, "C 用 10 mm/s；每個點 150 回合；材料都是 54 顆擬合的", transform=ax.transAxes,
            fontsize=9.5, color=INK2, va="bottom")
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

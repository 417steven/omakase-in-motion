"""Deformation-only view of the ball-sushi grasps: no 夾散 rule. Success = the sushi ends up on the
plate (no push, miss, drop or off-plate); how much it was squashed is measured, not judged.

  python scripts/deform_report.py --eval results_balls/eval_notear/episodes.csv --out results_balls/deform_notear
  python scripts/deform_report.py --eval results_balls/eval/episodes.csv --out results_balls/deform   # tearing physics

Writes deform.csv (one row per group x setting) and balls_fig7_deform.png:
  left:  success rate against the permanent width set of the successful episodes (each setting a point)
  right: the permanent width set of the best setting of each group (box = 25-75 %, whiskers 5-95 %)
Teacher: every eval_teacher*mm run found next to --eval's folder is one point (it stops at 0.6 x that level).
"""
from __future__ import annotations

import argparse
import csv
import glob
import re
from pathlib import Path

import numpy as np

from balls_rescore import read, reclassify
from plot_fragile import DF_GROUPS, GROUP_ZH, INK, INK2, REF, SERIES, plt

COL = {"A": SERIES[0], "B": SERIES[1], "C": SERIES[2]}
SPEEDS = (0.05, 0.10, 0.15)


def ok(r):
    return reclassify(r, None, False) == ""


def summarize(rows):
    s = [r for r in rows if ok(r)]
    ps = np.array([float(r["perm_set_mm"]) for r in s])
    q = (lambda p: float(np.percentile(ps, p)) if len(ps) else float("nan"))
    by_v = {v: [r for r in rows if abs(float(r["belt_speed"]) - v) < 1e-6] for v in SPEEDS}
    return dict(n=len(rows), success=100 * len(s) / len(rows),
                **{f"success_{v:g}": (100 * sum(ok(r) for r in rs) / len(rs) if rs else float("nan")) for v, rs in by_v.items()},
                set_p5=q(5), set_p25=q(25), set_med=q(50), set_p75=q(75), set_p95=q(95), set_max=q(100),
                comp_med=float(np.median([float(r["max_comp_mm"]) for r in s])) if s else float("nan"),
                force_med=float(np.median([float(r["peak_force_N"]) for r in s])) if s else float("nan"),
                pieces_pct=100 * sum(int(r["pieces"]) >= 2 for r in rows) / len(rows), sets=ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True, help="episodes.csv of A/B/C/teacher")
    ap.add_argument("--teachers", default=None, help="glob of teacher episodes.csv at several levels "
                    "(default: <eval's parent>/eval_teacher*mm/episodes.csv, only with the tearing physics)")
    ap.add_argument("--df", default=None, help="folder with D/F runs (*/v*/episodes.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--box", nargs="+", default=None,
                    help="settings for the right panel as group:setting (default: each group's most successful)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = read(a.eval)
    table = []
    for g in ("A", "B", "C", "teacher"):
        for s in sorted({r["setting"] for r in rows if r["group"] == g}):
            table.append(dict(group=g, setting=s, **summarize([r for r in rows if r["group"] == g and r["setting"] == s])))
    tpaths = sorted(glob.glob(a.teachers)) if a.teachers else []
    teach = []
    for p in tpaths:
        L = float(re.search(r"teacher([\d.]+)mm", p).group(1))
        teach.append(dict(group="teacher_sweep", setting=f"停在 {0.6 * L:.2g} mm", stop_mm=0.6 * L, **summarize(read(p))))
    teach.sort(key=lambda t: t["stop_mm"])
    df = []
    if a.df:
        for key, label, col, ls in DF_GROUPS:
            rs = [r for p in glob.glob(str(Path(a.df) / "*" / "v*" / "episodes.csv")) for r in read(p) if r["group"] == key]
            if rs:
                df.append(dict(group=key, setting=label, col=col, **summarize(rs)))
    keys = [k for k in table[0] if k != "sets"]
    with open(out / "deform.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys + ["stop_mm"], extrasaction="ignore")
        w.writeheader()
        for t in table + teach + df:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.items()})
    best = {g: max((t for t in table if t["group"] == g), key=lambda t: t["success"]) for g in ("A", "B", "C", "teacher")}
    print(f"{'':28s} success  0.05/0.10/0.15     set med [p25-p75] p95   comp  force  pieces%")
    for t in table + teach + df:
        mark = "*" if any(t is b for b in best.values()) else " "
        print(f"{mark}{t['group']:8s}{t['setting']:20s} {t['success']:5.1f}%  "
              f"{t['success_0.05']:3.0f}/{t['success_0.1']:3.0f}/{t['success_0.15']:3.0f}   "
              f"{t['set_med']:4.2f} [{t['set_p25']:4.2f}-{t['set_p75']:4.2f}] {t['set_p95']:4.2f}  "
              f"{t['comp_med']:4.2f}  {t['force_med']:4.2f}  {t['pieces_pct']:4.1f}")

    # ------------------------------------------------------------------ figure
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=(1.35, 1)))
    for g in ("A", "B", "C"):
        ts = [t for t in table if t["group"] == g and t["success"] > 0]
        x = np.array([t["set_med"] for t in ts]); y = np.array([t["success"] for t in ts])
        ax.errorbar(x, y, xerr=[x - [t["set_p25"] for t in ts], [t["set_p75"] for t in ts] - x], fmt="o",
                    color=COL[g], ms=6, elinewidth=1, alpha=0.9, label=GROUP_ZH[g], capsize=0)
        if g == "C":                                  # name every C point at 10 mm/s by its force
            for t in ts:
                if t["setting"].endswith("v=10mm/s"):
                    ax.annotate(t["setting"].split(",")[0], (t["set_med"], t["success"]), xytext=(0, 7),
                                textcoords="offset points", color=COL[g], fontsize=8.5, ha="center")
        else:
            b = best[g]
            ax.annotate(b["setting"], (b["set_med"], b["success"]), xytext=(6, 5), textcoords="offset points",
                        color=COL[g], fontsize=9)
    if teach:
        ax.plot([t["set_med"] for t in teach], [t["success"] for t in teach], "-s", color=REF, ms=5, lw=1.2,
                label="老師（停在不同壓縮量）")
        for t in teach:
            ax.annotate(f"停 {t['stop_mm']:.2g}", (t["set_med"], t["success"]), xytext=(5, -11), textcoords="offset points",
                        color=INK2, fontsize=8)
    else:
        t = best["teacher"]
        ax.plot([t["set_med"]], [t["success"]], "s", color=REF, ms=7, label="老師（停在 1.8 mm）")
    for t in df:
        ax.plot([t["set_med"]], [t["success"]], "D", color=t["col"], ms=6, label=t["setting"],
                mfc="none" if "學停手" in t["setting"] else t["col"], mew=1.5)
    ax.set_xlabel("成功回合放下後的永久寬度變形（mm，點＝中位數，橫線＝25–75%）")
    ax.set_ylabel("成功率（%，放進盤子就算）")
    ax.set_ylim(-3, 103); ax.set_xlim(left=0)
    ax.set_xlim(0, max(5.6, ax.get_xlim()[1]))
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("每個設定：成功率 vs 壓扁多少（越左上越好）", loc="left", fontsize=11, color=INK)

    if a.box:
        groups = []
        for spec in a.box:
            g, _, s = spec.partition(":")
            groups.append((g, next(t for t in table if t["group"] == g and t["setting"] == (s or g))))
    else:
        groups = [("A", best["A"]), ("B", best["B"]), ("C", best["C"]), ("teacher", best["teacher"])]
    data = [b["sets"] for _, b in groups]
    bp = bx.boxplot(data, whis=(5, 95), widths=0.5, patch_artist=True, showfliers=True,
                    flierprops=dict(marker=".", ms=3, markeredgecolor=INK2), medianprops=dict(color=INK, lw=1.5))
    for patch, (g, _) in zip(bp["boxes"], groups):
        patch.set_facecolor(COL.get(g, REF)); patch.set_alpha(0.55); patch.set_edgecolor(COL.get(g, REF))
    bx.set_xticks(range(1, len(groups) + 1))
    short = {"A": "A 無軟墊", "B": "B 有軟墊", "C": "C 力的規則", "teacher": "老師"}
    names = [b["setting"].replace(",", "\n") if g != "teacher" else "停在 1.8 mm" for g, b in groups]
    bx.set_xticklabels([f"{short[g]}\n{nm}\n成功 {b['success']:.0f}%" for (g, b), nm in zip(groups, names)],
                       fontsize=8.5)
    bx.set_ylabel("永久寬度變形（mm）")
    bx.set_ylim(bottom=0)
    bx.set_title("選定的設定：成功回合壓扁的分布" if a.box else "各組成功率最高的設定：壓扁的分布",
                 loc="left", fontsize=11, color=INK)
    fig.suptitle("只看形變（不判夾散）：每種夾法把壽司壓扁多少", x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.905, "成功＝放進盤子（沒推到、沒漏夾、沒掉）；壽司寬 25 mm。" + a.note, fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "balls_fig7_deform.png", dpi=150)
    print("wrote", out / "deform.csv", "and", out / "balls_fig7_deform.png")


if __name__ == "__main__":
    main()

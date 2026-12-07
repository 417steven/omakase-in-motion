"""Plots for the plan's W6 figure list from eval_fragile.py output.

  python scripts/plot_fragile.py results_fragile [--speed-dir results_fragile_speed]

  fig1_success_vs_t.png          success vs tightness: best A, best B, best C, teacher
  fig2a_success_vs_w.png         success vs fixed opening (A, B)  - how wide is the working range
  fig2b_success_vs_F.png         success vs force threshold (C), one line per closing speed
  fig3_success_vs_close_speed.png  success vs closing speed (C, best F), one line per belt speed
  fig5_fail_breakdown.png        failure classes per group (best setting each)
  with --df-dir results_fragile_DF results_fragile_DF_rule:
  fig4_D_vs_F.png                D vs F vs belt speed (gripper stopped by the policy / by the force rule)
  fig1b_learned_vs_t.png         D / F vs tightness, teacher as reference

Labels are Traditional Chinese (needs a CJK font: Microsoft JhengHei on Windows,
Noto Sans CJK TC on Linux).
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# reference palette (validated: adjacent CVD >= 9.1, normal-vision >= 19.6 on the light surface)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
REF = "#8a8984"                                   # neutral, for the teacher (upper bound)
RAMP3 = ["#86b6ef", "#2a78d6", "#104281"]         # ordinal blue ramp, steps 250 / 450 / 650
FAILS = [("crushed", "夾散"), ("pushed", "推裂"), ("missed", "沒夾到"), ("dropped", "掉了"),
         ("place_bad", "放壞"), ("off_plate", "沒放進盤子")]
GROUP_ZH = {"A": "A 固定開口（無軟墊）", "B": "B 固定開口（有軟墊）", "C": "C 力的規則", "teacher": "老師（上限）"}
# learned groups: hue = tracking (D computed, F learned); line style = who stops the gripper
DF_GROUPS = [("D_rule", "D＋力規則", SERIES[3], "-"), ("F_rule", "F＋力規則", SERIES[4], "-"),
             ("D", "D 學停手", SERIES[3], ":"), ("F", "F 學停手", SERIES[4], ":")]

plt.rcParams.update({
    "font.sans-serif": ["Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans TC", "DejaVu Sans"],
    "axes.unicode_minus": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10.5,
})


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in rows:
        r["success"] = r["success"] == "True"
        r["t"] = float(r["t"]); r["belt_speed"] = float(r["belt_speed"])
    return rows


def rate(rs):
    return 100.0 * np.mean([r["success"] for r in rs]) if rs else np.nan


def best_setting(rows, group, speed=0.10):
    by = defaultdict(list)
    for r in rows:
        if r["group"] == group and abs(r["belt_speed"] - speed) < 1e-9:
            by[r["setting"]].append(r)
    return max(by, key=lambda s: rate(by[s])) if by else None


def _finish(ax, fig, out, title, sub=None):
    _place_end_labels(ax)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=22 if sub else 10)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9.5, color=INK2, va="bottom")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


def _line(ax, x, y, color, label, ls="-"):
    ax.plot(x, y, ls, color=color, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.5, label=label, zorder=3)
    if len(y) and not np.isnan(y[-1]):
        ax._end_labels = getattr(ax, "_end_labels", []) + [(x[-1], y[-1], label, color)]


def _place_end_labels(ax, gap=6.5):
    """direct labels at the line ends, pushed apart vertically so they never overlap"""
    items = sorted(getattr(ax, "_end_labels", []), key=lambda it: it[1])
    ys = [it[1] for it in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    top = 103
    if ys and ys[-1] > top:                      # shift the stack down if it runs off the top
        shift = ys[-1] - top
        ys = [y - shift for y in ys]
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - gap)
    from matplotlib.transforms import offset_copy
    tr = offset_copy(ax.transData, fig=ax.figure, x=9, y=0, units="points")
    for (x, y, label, color), yl in zip(items, ys):
        ax.text(x, yl, f"{label}  {y:.0f}%", transform=tr, va="center", fontsize=9, color=INK)


def fig1(rows, out):
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ts = sorted({r["t"] for r in rows})
    for i, g in enumerate(["A", "B", "C"]):
        s = best_setting(rows, g)
        if s is None:
            continue
        y = [rate([r for r in rows if r["group"] == g and r["setting"] == s and r["t"] == t
                   and abs(r["belt_speed"] - 0.10) < 1e-9]) for t in ts]
        _line(ax, ts, y, SERIES[i], f"{g}（{s}）")
    y = [rate([r for r in rows if r["group"] == "teacher" and r["t"] == t and abs(r["belt_speed"] - 0.10) < 1e-9])
         for t in ts]
    _line(ax, ts, y, REF, "老師", ls="--")
    ax.set_xlabel("緊實度 t（0 最鬆、1 最緊）"); ax.set_ylabel("成功率（%）")
    ax.set_ylim(0, 105); ax.set_xlim(min(ts) - 0.05, max(ts) + 0.42); ax.set_xticks(ts)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    _finish(ax, fig, out, "成功率對緊實度（各組最好的設定）", "輸送帶 0.10 m/s，每點 50 回合")


def fig1b(rows, out):
    """learned groups D / F (both ways of stopping the gripper) vs tightness, teacher as reference"""
    names = [g for g, *_ in DF_GROUPS]
    if not any(r["group"] in names for r in rows):
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ts = sorted({r["t"] for r in rows})
    for g, zh, color, ls in DF_GROUPS:
        if any(r["group"] == g for r in rows):       # all training seeds pooled
            y = [rate([r for r in rows if r["group"] == g and r["t"] == t and abs(r["belt_speed"] - 0.10) < 1e-9])
                 for t in ts]
            _line(ax, ts, y, color, zh, ls)
    y = [rate([r for r in rows if r["group"] == "teacher" and r["t"] == t and abs(r["belt_speed"] - 0.10) < 1e-9])
         for t in ts]
    _line(ax, ts, y, REF, "老師", ls="--")
    for t in (min(ts), max(ts)):                     # the plan holds these two out of training
        ax.axvspan(t - 0.04, t + 0.04, color=GRID, alpha=0.6, lw=0, zorder=0)
    ax.set_xlabel("緊實度 t（0 最鬆、1 最緊；灰底＝訓練時沒看過）"); ax.set_ylabel("成功率（%）")
    ax.set_ylim(0, 105); ax.set_xlim(min(ts) - 0.05, max(ts) + 0.42); ax.set_xticks(ts)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=5, frameon=False, fontsize=9)
    _finish(ax, fig, out, "學習組：成功率對緊實度", "輸送帶 0.10 m/s，3 個訓練種子合計（每點 150 回合）")


def fig2a(rows, out):
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for i, g in enumerate(["A", "B"]):
        pts = []
        for s in {r["setting"] for r in rows if r["group"] == g}:
            m = re.match(r"w=(\d+)mm", s)
            if m:
                pts.append((int(m.group(1)), rate([r for r in rows if r["group"] == g and r["setting"] == s])))
        pts.sort()
        if pts:
            _line(ax, [p[0] for p in pts], [p[1] for p in pts], SERIES[i], GROUP_ZH[g])
        hard = [r for r in rows if r["group"] == g and r["setting"].startswith("w=hard")]
        if hard:
            ax.scatter([17.2], [rate(hard)], s=55, marker="D", color=SERIES[i], edgecolor=SURFACE, lw=1.5, zorder=4)
    ax.axvline(17.6, color=GRID, lw=1)
    ax.set_xticks([17.2, 18, 19, 20, 21, 22]); ax.set_xticklabels(["硬物\n夾法", "18", "19", "20", "21", "22"])
    ax.set_xlabel("固定開口 w（mm）；壽司寬 21–25 mm"); ax.set_ylabel("成功率（%）")
    ax.set_ylim(0, 105); ax.set_xlim(16.8, 24.2)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    _finish(ax, fig, out, "成功率對固定開口", "輸送帶 0.10 m/s，所有緊實度合計（每點 250 回合）；菱形＝硬壽司示範的夾法")


def fig2b(rows, out):
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    c = [r for r in rows if r["group"] == "C" and abs(r["belt_speed"] - 0.10) < 1e-9]
    for i, v in enumerate((1, 3, 10)):
        pts = []
        for s in {r["setting"] for r in c}:
            m = re.match(r"F=([\d.]+)N,v=(\d+)mm/s", s)
            if m and int(m.group(2)) == v:
                pts.append((float(m.group(1)), rate([r for r in c if r["setting"] == s])))
        pts.sort()
        if pts:
            _line(ax, [p[0] for p in pts], [p[1] for p in pts], RAMP3[i], f"閉合 {v} mm/s")
    ax.set_xscale("log"); ax.set_xticks([0.3, 0.5, 1, 2]); ax.set_xticklabels(["0.3", "0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_xlabel("停手的力門檻 F（N）"); ax.set_ylabel("成功率（%）")
    ax.set_ylim(0, 105); ax.set_xlim(0.26, 3.4)
    ax.legend(loc="lower center", frameon=False, fontsize=9, ncol=3)
    _finish(ax, fig, out, "C 組：成功率對力門檻", "輸送帶 0.10 m/s，所有緊實度合計（每點 250 回合）")


def fig3(rows, out):
    c = [r for r in rows if r["group"] == "C"]
    speeds = sorted({r["belt_speed"] for r in c})
    if len(speeds) < 2:
        print("skip fig3: C was only run at one belt speed")
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    Fs = sorted({re.match(r"F=([\d.]+)N", r["setting"]).group(1) for r in c})
    F = Fs[0] if len(Fs) == 1 else None
    for i, sp in enumerate(speeds[:3]):
        pts = []
        for v in (1, 3, 10):
            rs = [r for r in c if abs(r["belt_speed"] - sp) < 1e-9 and r["setting"].endswith(f"v={v}mm/s")
                  and (F is None or r["setting"].startswith(f"F={F}N"))]
            if rs:
                pts.append((v, rate(rs)))
        _line(ax, [p[0] for p in pts], [p[1] for p in pts], RAMP3[i], f"輸送帶 {sp:.2f} m/s")
    ax.set_xscale("log"); ax.set_xticks([1, 3, 10]); ax.set_xticklabels(["1", "3", "10"]); ax.minorticks_off()
    ax.set_xlabel("夾爪閉合速度（mm/s）"); ax.set_ylabel("成功率（%）")
    ax.set_ylim(0, 105); ax.set_xlim(0.8, 22)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    _finish(ax, fig, out, "快慢衝突：成功率對夾爪閉合速度（C 組）",
            f"F = {F} N，所有緊實度合計" if F else "所有緊實度合計")


def fig5(rows, out):
    groups = []
    for g in ["A", "B", "C"]:
        s = best_setting(rows, g)
        if s:
            groups.append((f"{g}（{s}）", [r for r in rows if r["group"] == g and r["setting"] == s
                                          and abs(r["belt_speed"] - 0.10) < 1e-9]))
    for g, zh, _, _ in DF_GROUPS:                     # learned groups, all seeds pooled
        rs = [r for r in rows if r["group"] == g and abs(r["belt_speed"] - 0.10) < 1e-9]
        if rs:
            groups.append((zh, rs))
    t = [r for r in rows if r["group"] == "teacher" and abs(r["belt_speed"] - 0.10) < 1e-9]
    if t:
        groups.append(("老師", t))
    fig, ax = plt.subplots(figsize=(7.6, 0.75 * len(groups) + 1.9))
    ys = np.arange(len(groups))[::-1]
    for (name, rs), y in zip(groups, ys):
        left = 0.0
        n = len(rs)
        for k, (key, zh) in enumerate(FAILS):
            w = 100.0 * sum(r["fail"] == key for r in rs) / n
            if w > 0:
                ax.barh(y, w, left=left, height=0.55, color=SERIES[k], edgecolor=SURFACE, linewidth=1.5,
                        label=zh if y == ys[0] or zh not in ax.get_legend_handles_labels()[1] else None)
                left += w
        ax.text(left + 1, y, f"失敗 {left:.0f}%（成功 {rate(rs):.0f}%）", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(ys); ax.set_yticklabels([g[0] for g in groups])
    ax.set_xlabel("佔全部回合的比例（%）"); ax.set_xlim(0, max(60, ax.get_xlim()[1] + 25))
    ax.grid(axis="y", visible=False)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=6, frameon=False, fontsize=9)
    _finish(ax, fig, out, "失敗類別（各組最好的設定）", "輸送帶 0.10 m/s，所有緊實度合計")


def fig4(rows, out):
    """D vs F: success vs belt speed, one dot per training seed, line = mean over seeds"""
    names = [g for g, *_ in DF_GROUPS]
    if not any(r["group"] in names for r in rows):
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    speeds = sorted({r["belt_speed"] for r in rows if r["group"] in names})
    for g, zh, color, ls in DF_GROUPS:
        rs = [r for r in rows if r["group"] == g]
        if not rs:
            continue
        seeds = sorted({r["setting"] for r in rs})
        for s in seeds:
            ax.scatter(speeds, [rate([r for r in rs if r["setting"] == s and r["belt_speed"] == v]) for v in speeds],
                       s=22, color=color, alpha=0.45, zorder=2, edgecolor="none")
        _line(ax, speeds, [rate([r for r in rs if r["belt_speed"] == v]) for v in speeds], color, zh, ls)
    ax.set_xticks(speeds); ax.set_xticklabels([f"{v:.2f}" for v in speeds])
    ax.set_xlabel("輸送帶速度（m/s）"); ax.set_ylabel("成功率（%）")
    ax.set_ylim(0, 105); ax.set_xlim(min(speeds) - 0.02, max(speeds) + 0.06)
    ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=2)
    _finish(ax, fig, out, "D 對 F：成功率對輸送帶速度",
            "顏色＝追蹤（D 算的、F 學的）；實線＝力規則停手，點線＝策略自己停；淡點＝單一種子")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--speed-dir", default=None, help="extra C run at several belt speeds (for fig3)")
    ap.add_argument("--teacher-dir", default=None, help="replace the teacher rows with this run (e.g. 10 mm/s)")
    ap.add_argument("--df-dir", nargs="+", default=None,
                    help="folder(s) with one eval_policy_fragile.py output per D/F model, "
                         "e.g. results_fragile_DF results_fragile_DF_rule")
    args = ap.parse_args()
    d = Path(args.results)
    rows = load(d / "episodes.csv")
    if args.teacher_dir:
        rows = [r for r in rows if r["group"] != "teacher"] + load(Path(args.teacher_dir) / "episodes.csv")
    if args.df_dir:
        for d_ in args.df_dir:
            for f in sorted(Path(d_).glob("*/episodes.csv")):
                rows += load(f)
        fig4(rows, d / "fig4_D_vs_F.png")
        fig1b(rows, d / "fig1b_learned_vs_t.png")
    fig1(rows, d / "fig1_success_vs_t.png")
    fig2a(rows, d / "fig2a_success_vs_w.png")
    fig2b(rows, d / "fig2b_success_vs_F.png")
    fig5(rows, d / "fig5_fail_breakdown.png")
    if args.speed_dir:
        fig3(load(Path(args.speed_dir) / "episodes.csv"), d / "fig3_success_vs_close_speed.png")


if __name__ == "__main__":
    main()

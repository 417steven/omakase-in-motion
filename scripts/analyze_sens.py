"""Sensitivity analysis (plan: 硬度和散掉門檻各放大、縮小一倍; pad stiffness 0.5 / 1.0 N/mm).

  python scripts/analyze_sens.py results_fragile_sens

Expects <dir>/<cond>/episodes.csv from eval_fragile.py for cond in
base, k0.5, k2, brk0.5, brk2, pad0.5, pad1.0 (missing ones are skipped). All conditions use the
same episodes (seed i -> same sushi and belt), so differences vs base are paired.

  figS1_fixed_setting.png  each group's best baseline setting held fixed, success vs each factor
                           (hollow marker = best setting re-tuned under that condition)
  figS2_window_w.png       A / B success vs fixed opening, one line per factor level
  figS3_C_vs_F.png         C success vs force threshold (closing 10 mm/s), one line per factor level
  sens_table.md            the numbers; paired difference vs base with a 95 % interval
  sens_long.csv            success and failure classes per condition / group / setting
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_fragile import FAILS, GRID, INK, INK2, RAMP3, REF, SERIES, SURFACE, load, rate

V = 0.10
FACTORS = [  # (title, [(cond, level label), ...]) low -> high, base in the middle
    ("壽司硬度", [("k0.5", "×0.5"), ("base", "×1"), ("k2", "×2")]),
    ("散掉門檻（可壓縮量）", [("brk0.5", "×0.5"), ("base", "×1"), ("brk2", "×2")]),
    ("軟墊硬度（N/mm）", [("pad0.5", "0.5"), ("base", "0.75"), ("pad1.0", "1.0")]),
]
COND_ZH = {"base": "基準", "k0.5": "壽司硬度 ×0.5", "k2": "壽司硬度 ×2", "brk0.5": "散掉門檻 ×0.5",
           "brk2": "散掉門檻 ×2", "pad0.5": "軟墊 0.5 N/mm", "pad1.0": "軟墊 1.0 N/mm"}
GROUPS = [("A", "A 無軟墊固定開口", SERIES[0], "-"), ("B", "B 有軟墊固定開口", SERIES[1], "-"),
          ("C", "C 力的規則", SERIES[2], "-"), ("teacher", "老師", REF, "--")]


def at_v(rows, group, setting=None):
    return [r for r in rows if r["group"] == group and abs(r["belt_speed"] - V) < 1e-9
            and (setting is None or r["setting"] == setting)]


def best(rows, group):
    sets = sorted({r["setting"] for r in at_v(rows, group)})
    return max(sets, key=lambda s: rate(at_v(rows, group, s))) if sets else None


def paired(rows, base, group, setting):
    """mean success difference (pp) vs base over the same episodes, and its 95 % half-width"""
    key = lambda r: (r["t"], r["seed"])  # noqa: E731
    b = {key(r): r["success"] for r in at_v(base, group, setting)}
    d = [int(r["success"]) - int(b[key(r)]) for r in at_v(rows, group, setting) if key(r) in b]
    if len(d) < 2:
        return np.nan, np.nan
    d = np.asarray(d, float)
    return 100 * d.mean(), 196 * d.std(ddof=1) / np.sqrt(len(d))


def fail_mix(rs):
    n = len(rs)
    return {zh: 100.0 * sum(r["fail"] == k for r in rs) / n for k, zh in FAILS} if n else {}


def _label(ax, title, sub=None):
    ax.set_title(title, loc="left", fontsize=11.5, color=INK, pad=6)
    if sub:
        ax.text(0, -0.24, sub, transform=ax.transAxes, fontsize=9, color=INK2, va="top")


def figS1(data, fixed, out):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1), sharey=True)
    for ax, (title, levels) in zip(axes, FACTORS):
        xs = np.arange(len(levels))
        for g, zh, color, ls in GROUPS:
            ys, re_y = [], []
            for cond, _ in levels:
                rows = data.get(cond)
                ys.append(rate(at_v(rows, g, fixed[g])) if rows else np.nan)
                b = best(rows, g) if rows else None
                re_y.append(rate(at_v(rows, g, b)) if b and b != fixed[g] else np.nan)
            ax.plot(xs, ys, ls, color=color, lw=2, marker="o", ms=7, mec=SURFACE, mew=1.5, label=zh, zorder=3)
            ax.scatter(xs, re_y, s=48, facecolor=SURFACE, edgecolor=color, lw=1.8, zorder=4)
        ax.set_xticks(xs); ax.set_xticklabels([lab for _, lab in levels])
        ax.set_xlim(-0.35, len(levels) - 0.65); ax.set_ylim(0, 105)
        ax.axvline(1, color=GRID, lw=6, alpha=0.6, zorder=0)
        ax.set_axisbelow(True)
        _label(ax, title)
    axes[0].set_ylabel("成功率（%）")
    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], ls="", marker="o", ms=7, mfc=SURFACE, mec=INK2, mew=1.8)); l.append("重新調過的最佳設定")
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=9.5)
    fixed_txt = "、".join(f"{g if g != 'teacher' else '老師'} {s}" for g, s in fixed.items() if g != "teacher")
    fig.suptitle("敏感度：各組基準最佳設定不變時的成功率", x=0.01, y=0.985, ha="left", fontsize=13.5, color=INK)
    fig.text(0.01, 0.895, f"固定設定：{fixed_txt}；灰帶＝基準。輸送帶 0.10 m/s，所有緊實度合計（每點 250 回合）",
             fontsize=9.5, color=INK2)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.78, bottom=0.2, wspace=0.08)
    fig.savefig(out, dpi=150); plt.close(fig); print("wrote", out)


def _w_points(rows, g):
    pts = []
    for s in {r["setting"] for r in at_v(rows, g)}:
        m = re.match(r"w=(\d+)mm", s)
        if m:
            pts.append((int(m.group(1)), rate(at_v(rows, g, s))))
    return sorted(pts)


def figS2(data, out):
    fig, axes = plt.subplots(3, 2, figsize=(10, 9.6), sharex=True, sharey=True)
    for row, (title, levels) in enumerate(FACTORS):
        for col, g in enumerate(["A", "B"]):
            ax = axes[row, col]
            for i, (cond, lab) in enumerate(levels):
                rows = data.get(cond)
                if not rows:
                    continue
                pts = _w_points(rows, g)
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=RAMP3[i], lw=2, marker="o", ms=6,
                        mec=SURFACE, mew=1.5, label=f"{lab}{'（基準）' if cond == 'base' else ''}", zorder=3)
            ax.set_ylim(0, 105); ax.set_xlim(17.6, 22.4); ax.set_xticks([18, 19, 20, 21, 22])
            ax.set_axisbelow(True)
            note = "（軟墊硬度不影響）" if g == "A" and row == 2 else ""
            _label(ax, f"{title} — {'A 無軟墊' if g == 'A' else 'B 有軟墊'}{note}")
            ax.legend(loc="lower left", frameon=False, fontsize=9)
        axes[row, 0].set_ylabel("成功率（%）")
    for ax in axes[-1]:
        ax.set_xlabel("固定開口 w（mm）；壽司寬 21–25 mm")
    fig.text(0.01, 0.988, "敏感度：固定開口的可用範圍", fontsize=13.5, color=INK, va="top")
    fig.text(0.01, 0.958, "輸送帶 0.10 m/s，所有緊實度合計（每點 250 回合）", fontsize=9.5, color=INK2, va="top")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.07, hspace=0.3, wspace=0.08)
    fig.savefig(out, dpi=150); plt.close(fig); print("wrote", out)


def figS3(data, out, v_close=10):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0), sharey=True)
    for ax, (title, levels) in zip(axes, FACTORS):
        for i, (cond, lab) in enumerate(levels):
            rows = data.get(cond)
            if not rows:
                continue
            pts = []
            for s in {r["setting"] for r in at_v(rows, "C")}:
                m = re.match(r"F=([\d.]+)N,v=(\d+)mm/s", s)
                if m and int(m.group(2)) == v_close:
                    pts.append((float(m.group(1)), rate(at_v(rows, "C", s))))
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=RAMP3[i], lw=2, marker="o", ms=6,
                    mec=SURFACE, mew=1.5, label=f"{lab}{'（基準）' if cond == 'base' else ''}", zorder=3)
        ax.set_xscale("log"); ax.set_xticks([0.3, 0.5, 1, 2]); ax.set_xticklabels(["0.3", "0.5", "1", "2"])
        ax.minorticks_off(); ax.set_xlim(0.26, 2.4); ax.set_ylim(0, 105); ax.set_axisbelow(True)
        ax.set_xlabel("停手的力門檻 F（N）")
        ax.legend(loc="lower left", frameon=False, fontsize=9)
        _label(ax, title)
    axes[0].set_ylabel("成功率（%）")
    fig.suptitle(f"敏感度：C 組成功率對力門檻（閉合 {v_close} mm/s）", x=0.01, y=0.985, ha="left", fontsize=13.5, color=INK)
    fig.text(0.01, 0.895, "輸送帶 0.10 m/s，所有緊實度合計（每點 250 回合）", fontsize=9.5, color=INK2)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.78, bottom=0.17, wspace=0.08)
    fig.savefig(out, dpi=150); plt.close(fig); print("wrote", out)


def tables(data, fixed, out_md, out_csv):
    base = data["base"]
    conds = [c for c in COND_ZH if c in data]
    lines = ["# 敏感度分析結果", "",
             "輸送帶 0.10 m/s，所有緊實度合計。Δ＝跟基準比的差（百分點），用的是同一批回合的成對差，± 是 95% 區間。", "",
             "## 1. 基準最佳設定不變", "",
             "| 條件 | " + " | ".join(f"{g}（{s}）" if g != 'teacher' else '老師' for g, s in fixed.items()) + " |",
             "|---|" + "---|" * len(fixed)]
    for c in conds:
        cells = []
        for g, s in fixed.items():
            r = rate(at_v(data[c], g, s))
            if c == "base":
                cells.append(f"{r:.0f}%")
            else:
                d, ci = paired(data[c], base, g, s)
                cells.append(f"{r:.0f}%（{d:+.0f}±{ci:.0f}）")
        lines.append(f"| {COND_ZH[c]} | " + " | ".join(cells) + " |")
    lines += ["", "## 2. 重新調過的最佳設定", "", "| 條件 | A | B | C |", "|---|---|---|---|"]
    for c in conds:
        cells = []
        for g in ("A", "B", "C"):
            b = best(data[c], g)
            cells.append(f"{b} {rate(at_v(data[c], g, b)):.0f}%" if b else "—")
        lines.append(f"| {COND_ZH[c]} | " + " | ".join(cells) + " |")
    ts = sorted({r["t"] for r in base})
    lines += ["", "## 3. 最鬆（t=%g）和最緊（t=%g）的壽司，基準最佳設定不變" % (ts[0], ts[-1]), "",
              "| 條件 | " + " | ".join(f"{g if g != 'teacher' else '老師'} 鬆／緊" for g in fixed) + " |",
              "|---|" + "---|" * len(fixed)]
    for c in conds:
        cells = []
        for g, s in fixed.items():
            rs = at_v(data[c], g, s)
            cells.append(f"{rate([r for r in rs if r['t'] == ts[0]]):.0f}／{rate([r for r in rs if r['t'] == ts[-1]]):.0f}%")
        lines.append(f"| {COND_ZH[c]} | " + " | ".join(cells) + " |")
    lines += ["", "## 4. 失敗類別（基準最佳設定不變，佔全部回合 %）", "",
              "| 條件 | 組 | " + " | ".join(zh for _, zh in FAILS) + " |", "|---|---|" + "---|" * len(FAILS)]
    long = []
    for c in conds:
        for g, s in fixed.items():
            mix = fail_mix(at_v(data[c], g, s))
            lines.append(f"| {COND_ZH[c]} | {g if g != 'teacher' else '老師'} | "
                         + " | ".join(f"{mix[zh]:.0f}" for _, zh in FAILS) + " |")
        for g in ("A", "B", "C", "teacher"):
            for s in sorted({r["setting"] for r in at_v(data[c], g)}):
                rs = at_v(data[c], g, s)
                long.append(dict(cond=c, group=g, setting=s, n=len(rs), success=round(rate(rs), 1),
                                 **{k: round(v, 1) for k, v in zip([k for k, _ in FAILS], fail_mix(rs).values())}))
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8"); print("wrote", out_md)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(long[0])); w.writeheader(); w.writerows(long)
    print("wrote", out_csv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="results_fragile_sens")
    args = ap.parse_args()
    d = Path(args.dir)
    data = {c: load(d / c / "episodes.csv") for c in COND_ZH if (d / c / "episodes.csv").exists()}
    print("conditions:", ", ".join(f"{c} ({len(r)})" for c, r in data.items()))
    if "base" not in data:
        raise SystemExit("need <dir>/base/episodes.csv")
    fixed = {g: best(data["base"], g) for g, *_ in GROUPS}
    print("baseline best:", fixed)
    figS1(data, fixed, d / "figS1_fixed_setting.png")
    figS2(data, d / "figS2_window_w.png")
    figS3(data, d / "figS3_C_vs_F.png")
    tables(data, fixed, d / "sens_table.md", d / "sens_long.csv")


if __name__ == "__main__":
    main()

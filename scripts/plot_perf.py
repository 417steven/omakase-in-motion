"""Performance of every group (A, B, C, teacher, D, F) under the deformation-only view: no 夾散 rule,
success = the sushi ends up on the plate; how much it was squashed is shown separately.

  python scripts/plot_perf.py --out results_balls/perf

Sources (defaults):
  A / B / C / teacher  results_balls/eval_notear_dt9600/episodes.csv   (does not tear, step 1/9600)
  D / F                results_balls_DF_3mm/*/v*/episodes.csv         (OLD physics: tears, step 1/4800;
                       not re-run yet, so they are hatched and labelled)
Writes perf_1_success.png, perf_2_outcomes.png, perf_3_deform.png, perf_all.png and perf.csv.
E (PPO) was never trained (README_fragile.md: C already close to the teacher).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from balls_rescore import read, reclassify
from plot_balls import load_df
from plot_fragile import INK, INK2, RAMP3, REF, SERIES, SURFACE, plt

SPEEDS = (0.05, 0.10, 0.15)
# (key, group, setting or None, label, colour, old physics?)
ITEMS = [
    ("A", "A", "w=20mm", "A 固定開口\n無軟墊 w=20mm", SERIES[0], False),
    ("B", "B", "w=20mm", "B 固定開口\n有軟墊 w=20mm", SERIES[1], False),
    ("C05", "C", "F=0.5N,v=10mm/s", "C 力的規則\n0.5 N", SERIES[2], False),
    ("C10", "C", "F=1.0N,v=10mm/s", "C 力的規則\n1.0 N", SERIES[2], False),
    ("T", "teacher", None, "老師\n停在 1.8 mm", REF, False),
    ("Dr", "D_rule", None, "D 算追蹤\n＋力規則", SERIES[3], True),
    ("D", "D", None, "D 算追蹤\n學停手", SERIES[3], True),
    ("Fr", "F_rule", None, "F 學追蹤\n＋力規則", SERIES[4], True),
    ("F", "F", None, "F 學追蹤\n學停手", SERIES[4], True),
]
OUTCOMES = [("", "成功", "#1baf7a"), ("pushed", "推到", SERIES[4]), ("missed", "沒夾到", SERIES[3]),
            ("dropped", "掉了", SERIES[0]), ("place_bad", "放壞", "#7d5fb0"), ("off_plate", "沒放進盤子", REF)]
OLD_NOTE = "斜線＝D／F 只有舊物理的結果（壽司會斷、步長 1/4800 秒），還沒用新物理重跑"


def fail(r):
    return reclassify(r, None, False)


def gather(new_rows, df_rows):
    data = {}
    for key, g, s, *_ in ITEMS:
        src = df_rows if g in ("D", "F", "D_rule", "F_rule") else new_rows
        data[key] = [r for r in src if r["group"] == g and (s is None or r["setting"] == s)]
    return data


def rate(rs):
    return 100.0 * np.mean([fail(r) == "" for r in rs]) if rs else np.nan


def _xt(ax):
    ax.set_xticks(range(len(ITEMS)))
    ax.set_xticklabels([it[3] for it in ITEMS], fontsize=8.5)
    ax.grid(axis="x", visible=False)
    k = next(i for i, it in enumerate(ITEMS) if it[5])
    ax.axvline(k - 0.5, color=INK2, lw=0.8, ls=":")


def panel_success(ax, data):
    wbar = 0.26
    for k, (sp, col) in enumerate(zip(SPEEDS, RAMP3)):
        for i, (key, *_r, old) in enumerate(ITEMS):
            rs = [r for r in data[key] if abs(float(r["belt_speed"]) - sp) < 1e-9]
            y = rate(rs); x = i + (k - 1) * wbar
            ax.bar(x, y, wbar, color=col, edgecolor=SURFACE if not old else INK2, lw=1.2 if not old else 0.6,
                   hatch="////" if old else None, label=f"輸送帶 {sp:.2f} m/s" if i == 0 else None)
            ax.text(x, y + 1, f"{y:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK2, zorder=4,
                    bbox=dict(fc=SURFACE, ec="none", pad=0.4))
    for i, (key, *_r) in enumerate(ITEMS):                      # overall rate as a short ink bar above
        y = rate(data[key])
        ax.plot([i - 1.5 * wbar, i + 1.5 * wbar], [y, y], color=INK, lw=1.6, zorder=3)
        ax.text(i, max(y, *(rate([r for r in data[key] if abs(float(r["belt_speed"]) - sp) < 1e-9])
                            for sp in SPEEDS)) + 7, f"{y:.0f}%", ha="center", fontsize=9.5, color=INK, weight="bold")
    _xt(ax)
    ax.set_ylabel("成功率（%）"); ax.set_ylim(0, 112)
    ax.plot([], [], color=INK, lw=1.6, label="三種速度合計")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=9)


def panel_outcomes(ax, data):
    bottom = np.zeros(len(ITEMS))
    for k, zh, col in OUTCOMES:
        vals = np.array([100.0 * np.mean([fail(r) == k for r in data[it[0]]]) for it in ITEMS])
        if vals.sum() == 0:
            continue
        for i, it in enumerate(ITEMS):
            ax.bar(i, vals[i], 0.62, bottom=bottom[i], color=col, edgecolor=SURFACE, lw=1.5,
                   hatch="////" if it[5] else None, label=zh if i == 0 else None)
            if vals[i] >= 7:
                ax.text(i, bottom[i] + vals[i] / 2, f"{vals[i]:.0f}", ha="center", va="center", fontsize=8.5,
                        color=INK if (it[5] or not k) else "white",
                        bbox=dict(fc=SURFACE, ec="none", pad=1.0) if it[5] else None)
        bottom += vals
    _xt(ax)
    ax.set_ylabel("回合比例（%）"); ax.set_ylim(0, 100)
    ax.legend(frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=9)


def panel_deform(ax, data):
    rng = np.random.default_rng(0)
    for i, (key, _g, _s, _l, col, old) in enumerate(ITEMS):
        ps = np.array([float(r["perm_set_mm"]) for r in data[key] if fail(r) == ""])
        if len(ps) >= 10:
            bp = ax.boxplot([ps], positions=[i], widths=0.5, whis=(5, 95), patch_artist=True,
                            flierprops=dict(marker=".", ms=3, markeredgecolor=INK2),
                            medianprops=dict(color=INK, lw=1.5))
            bp["boxes"][0].set_facecolor(col); bp["boxes"][0].set_alpha(0.55); bp["boxes"][0].set_edgecolor(col)
            if old:
                bp["boxes"][0].set_hatch("////")
        elif len(ps):
            ax.plot(i + rng.uniform(-0.12, 0.12, len(ps)), ps, "o", ms=5, color=col,
                    mfc="none" if old else col, mew=1.4)
        ax.text(i, -0.35, f"n={len(ps)}", ha="center", va="top", fontsize=8, color=INK2)
    _xt(ax)
    ax.set_ylabel("永久寬度變形（mm）"); ax.set_ylim(-0.8, None)
    ax.axhline(0, color=INK2, lw=0.6)


def table(data):
    out = []
    for key, g, s, lab, _c, old in ITEMS:
        rs = data[key]
        ps = [float(r["perm_set_mm"]) for r in rs if fail(r) == ""]
        out.append(dict(group=g, setting=s or g, label=lab.replace("\n", " "), physics="old 1/4800 tears" if old
                        else "new 1/9600 no tear", n=len(rs), success_pct=round(rate(rs), 1),
                        **{f"success_{sp:g}": round(rate([r for r in rs if abs(float(r["belt_speed"]) - sp) < 1e-9]), 1)
                           for sp in SPEEDS},
                        set_median_mm=round(float(np.median(ps)), 2) if ps else None,
                        **{f"pct_{k or 'success'}": round(100.0 * np.mean([fail(r) == k for r in rs]), 1)
                           for k, _z, _c in OUTCOMES}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default="results_balls/eval_notear_dt9600/episodes.csv")
    ap.add_argument("--df", default="results_balls_DF_3mm")
    ap.add_argument("--out", default="results_balls/perf")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = gather(read(a.new), load_df(a.df))
    rows = table(data)
    with open(out / "perf.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['label']:22s} {r['physics']:18s} n={r['n']:3d}  {r['success_pct']:5.1f}%  "
              f"{r['success_0.05']:5.1f}/{r['success_0.1']:5.1f}/{r['success_0.15']:5.1f}  set {r['set_median_mm']}")

    sub_common = "成功＝放進盤子（不判夾散）；A／B／C／老師：54 顆、壽司不會斷、步長 1/9600 秒，每組 150 回合"
    specs = [("perf_1_success.png", "各組成功率（只看形變）", panel_success,
              sub_common + "；每根柱 50 回合"),
             ("perf_2_outcomes.png", "各組的結果分布", panel_outcomes, sub_common + "；三種輸送帶速度合計"),
             ("perf_3_deform.png", "成功回合被壓扁多少", panel_deform,
              "壽司寬 25 mm；箱子＝25–75%，鬚＝5–95%，成功不到 10 回合的直接畫點")]
    for fn, title, fn_panel, sub in specs:
        fig, ax = plt.subplots(figsize=(11, 4.9))
        fn_panel(ax, data)
        ax.set_title(title, loc="left", fontsize=13, color=INK, pad=34)
        ax.text(0, 1.035, sub + "\n" + OLD_NOTE, transform=ax.transAxes, fontsize=8.8, color=INK2, va="bottom")
        fig.tight_layout(); fig.savefig(out / fn, dpi=150); plt.close(fig)
    fig, axs = plt.subplots(3, 1, figsize=(11, 14.5))
    for ax, (_fn, title, fn_panel, _s) in zip(axs, specs):
        fn_panel(ax, data)
        ax.set_title(title, loc="left", fontsize=12, color=INK)
    fig.suptitle("小球壽司：A／B／C／D／F 各組表現（只看形變）", x=0.01, ha="left", fontsize=15, color=INK)
    fig.text(0.01, 0.962, sub_common + "\n" + OLD_NOTE + "；E 組（PPO）沒有做", fontsize=9.5, color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.945), h_pad=3)
    fig.savefig(out / "perf_all.png", dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()

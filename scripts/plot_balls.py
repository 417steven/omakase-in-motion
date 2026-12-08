"""Figures for the ball-sushi evaluation (scripts/eval_balls.py output).

  python scripts/plot_balls.py results_balls/eval

  balls_fig1_success_vs_w.png     A / B: success vs fixed opening, teacher as reference
  balls_fig2_success_vs_F.png     C: success vs force threshold, one line per closing speed
  balls_fig3_fail_breakdown.png   failure classes, best setting of each group (all belt speeds)
  balls_fig4_rule_sensitivity.png best setting of each group vs the 夾散 rule (permanent set 1-5 mm)
  balls_fig5_all_groups.png       every group per belt speed (--df-dir adds D / F)

Another 夾散 threshold: re-score first (scripts/balls_rescore.py), then plot the re-scored folder.

Labels are Traditional Chinese; palette and style from plot_fragile.py.
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from plot_fragile import FAILS, GRID, INK, INK2, RAMP3, REF, SERIES, SURFACE, plt  # noqa: F401

GROUP_ZH = {"A": "A 固定開口（無軟墊）", "B": "B 固定開口（有軟墊）", "C": "C 力的規則", "teacher": "老師（特權：看真實壓縮）"}
SPEEDS = (0.05, 0.10, 0.15)
CRUSH_MM = 3.0   # 夾散 threshold shown on the figures; main() takes it from the rows (balls_rescore.py
                 # writes crush_set_mm) or --crush-set. Results before 2026-12-08 used 2.5 mm.


def first_cross(x, y, level):
    """x where y first reaches level (linear between samples); None if never"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    k = np.flatnonzero(y >= level)
    if len(k) == 0:
        return None
    k = int(k[0])
    if k == 0:
        return float(x[0])
    return float(x[k - 1] + (level - y[k - 1]) * (x[k] - x[k - 1]) / (y[k] - y[k - 1]))


def load(d):
    rows = list(csv.DictReader(open(Path(d) / "episodes.csv", encoding="utf-8")))
    for r in rows:
        r["success"] = r["success"] == "True"
        r["belt_speed"] = float(r["belt_speed"])
    return rows


def rate(rs):
    return 100.0 * np.mean([r["success"] for r in rs]) if rs else np.nan


def by_setting(rows, group, speed=None):
    out = defaultdict(list)
    for r in rows:
        if r["group"] == group and (speed is None or abs(r["belt_speed"] - speed) < 1e-9):
            out[r["setting"]].append(r)
    return out


def best(rows, group):
    b = by_setting(rows, group)
    return max(b, key=lambda s: rate(b[s])) if b else None


def finish(ax, fig, out, title, sub):
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=22)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9.5, color=INK2, va="bottom")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


def fig_w(rows, out):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for g, col in (("A", SERIES[0]), ("B", SERIES[1])):
        b = by_setting(rows, g, 0.10)
        ws = sorted((float(m.group(1)), s) for s in b if (m := re.match(r"w=(\d+(?:\.\d+)?)mm$", s)))
        if not ws:
            continue
        x = [w for w, _ in ws]; y = [rate(b[s]) for _, s in ws]
        ax.plot(x, y, "-o", color=col, lw=2, ms=6, label=GROUP_ZH[g])
        hard = [s for s in b if s.startswith("w=hard")]
        if hard:
            ax.annotate(f"硬壽司開口 {rate(b[hard[0]]):.0f}%", (x[-1], rate(b[hard[0]])), color=col, fontsize=9,
                        xytext=(6, 0), textcoords="offset points", va="center")
    t = by_setting(rows, "teacher", 0.10).get("teacher")
    if t:
        ax.axhline(rate(t), color=REF, ls="--", lw=1.5)
        ax.text(ax.get_xlim()[0], rate(t) + 1.5, f"老師 {rate(t):.0f}%", color=INK2, fontsize=9)
    ax.set_xlabel("夾爪固定開口 (mm)，壽司寬 25 mm"); ax.set_ylabel("成功率 (%)"); ax.set_ylim(-3, 103)
    ax.invert_xaxis()
    ax.legend(frameon=False, loc="lower left")
    finish(ax, fig, out, "小球壽司：固定開口要多準", f"輸送帶 0.10 m/s，每點 50 回合；材料照壓縮實驗擬合，每回合 ±10%；夾散門檻 {CRUSH_MM:g} mm")


def fig_F(rows, out):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    b = by_setting(rows, "C", 0.10)
    parsed = defaultdict(list)
    for s in b:
        m = re.match(r"F=([\d.]+)N,v=([\d.]+)mm/s", s)
        if m:
            parsed[float(m.group(2))].append((float(m.group(1)), s))
    for col, v in zip(RAMP3, sorted(parsed)):
        pts = sorted(parsed[v])
        ax.plot([F for F, _ in pts], [rate(b[s]) for _, s in pts], "-o", color=col, lw=2, ms=6,
                label=f"閉合 {v:g} mm/s")
    t = by_setting(rows, "teacher", 0.10).get("teacher")
    if t:
        ax.axhline(rate(t), color=REF, ls="--", lw=1.5)
        ax.text(0.3, rate(t) + 1.5, f"老師 {rate(t):.0f}%", color=INK2, fontsize=9)
    ticks = sorted({F for v in parsed for F, _ in parsed[v]})
    ax.set_xscale("log"); ax.set_xticks(ticks); ax.set_xticklabels([f"{F:g}" for F in ticks])
    ax.minorticks_off()
    ax.set_xlabel("停止夾的力 F (N)，單邊"); ax.set_ylabel("成功率 (%)"); ax.set_ylim(-3, 103)
    ax.legend(frameon=False, loc="upper right")
    finish(ax, fig, out, "小球壽司：C 組力的規則", f"輸送帶 0.10 m/s，每點 50 回合；夾散門檻 {CRUSH_MM:g} mm")


def fig_fail(rows, out):
    groups = [g for g in ("A", "B", "C", "teacher") if best(rows, g)]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    cols = ["#1baf7a"] + [SERIES[1], SERIES[4], SERIES[3], SERIES[0], "#7d5fb0", REF]
    names = [("", "成功")] + FAILS
    bottom = np.zeros(len(groups))
    for (k, zh), col in zip(names, cols):
        vals = []
        for g in groups:
            rs = by_setting(rows, g)[best(rows, g)]
            vals.append(100.0 * np.mean([(r["fail"] or "") == k for r in rs]))
        vals = np.array(vals)
        if vals.sum() == 0:
            continue
        ax.bar(range(len(groups)), vals, bottom=bottom, color=col, edgecolor=SURFACE, lw=2, label=zh, width=0.6)
        for i, v in enumerate(vals):
            if v >= 6:
                ax.text(i, bottom[i] + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if k else INK)
        bottom += vals
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([GROUP_ZH[g] + ("" if g == "teacher" else "\n" + best(rows, g)) for g in groups], fontsize=9)
    ax.set_ylabel("回合比例 (%)"); ax.set_ylim(0, 100)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=9)
    finish(ax, fig, out, "小球壽司：失敗原因（各組最好的設定）", f"三種輸送帶速度合計，每組 150 回合；夾散門檻 {CRUSH_MM:g} mm")


def fig_rule(d, rows, out):
    rs = list(csv.DictReader(open(Path(d) / "rescore.csv", encoding="utf-8")))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for g, col in zip(("A", "B", "C", "teacher"), (SERIES[0], SERIES[1], SERIES[2], REF)):
        s = best(rows, g)
        if not s:
            continue
        pts = defaultdict(list)
        for r in rs:
            if r["group"] == g and r["setting"] == s and r["pieces_count_as_crushed"] == "True":
                pts[float(r["set_mm"])].append(float(r["success"]))
        x = sorted(pts)
        ax.plot(x, [100 * np.mean(pts[v]) for v in x], marker="o", color=col, lw=2, ms=5,
                ls="--" if g == "teacher" else "-", label=GROUP_ZH[g] + ("" if g == "teacher" else f"（{s}）"))
    ax.axvline(CRUSH_MM, color=GRID, lw=6, zorder=0)
    ax.text(CRUSH_MM + 0.05, 101, f"目前規則 {CRUSH_MM:g} mm", color=INK2, fontsize=9, va="top")
    ax.set_xlabel("「夾散」門檻：寬度永久變形超過幾 mm 算夾散"); ax.set_ylabel("成功率 (%)"); ax.set_ylim(-3, 103)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    finish(ax, fig, out, "小球壽司：夾散規則改了，結論會不會變", "同一批回合重新判分（斷成兩塊以上一律算夾散），三種輸送帶速度合計")


def fig_press(curve_json, out):
    """press-test fit (top press as the real test) and the gripper-pad squeeze of the same model"""
    import json
    c = json.loads(Path(curve_json).read_text(encoding="utf-8"))
    sim, real, wd, mat = c["sim"], c["real"], c["width"], c["material"]
    fig, axs = plt.subplots(1, 3 if wd else 1, figsize=(13.5 if wd else 5.6, 4.3))
    ax = axs[0] if wd else axs
    for k, (tr, v) in enumerate(real["raw"].items()):
        ax.plot(v["d"], v["F"], "o", ms=2.5, color=GRID if k else "#c9c8c3", mec="none",
                label="實測（三次）" if k == 0 else None)
    ax.plot(real["grid_mm"], real["F_mean"], color=INK, lw=2, label="實測平均")
    ax.plot(sim["delta_mm"], sim["force_N"], color=SERIES[0], lw=2, label="小球模型")
    ax.axvline(real["set_mm"], color=INK2, ls="--", lw=1)
    ax.text(real["set_mm"] - 0.2, 13.4, f"實測殘留 {real['set_mm']:.1f}", color=INK2, fontsize=8.5, ha="right")
    if sim.get("set_mm") is not None:
        ax.axvline(sim["set_mm"], color=SERIES[0], ls="--", lw=1)
        ax.text(sim["set_mm"] - 0.2, 12.2, f"模型殘留 {sim['set_mm']:.1f}", color=SERIES[0], fontsize=8.5, ha="right")
    ax.set_xlim(0, 14); ax.set_ylim(0, 14.5)
    ax.set_xlabel("從上往下壓的變形量 (mm)"); ax.set_ylabel("總力 (N)")
    ax.set_title("① 從上壓（跟實驗一樣）", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    if wd:
        ax = axs[1]
        ax.plot(wd["comp_mm"], wd["force_N"], color=SERIES[1], lw=2)
        for F in (0.15, 0.3, 0.5, 1.0, 2.0):
            x = first_cross(wd["comp_mm"], wd["force_N"], F)
            if x is not None:
                sset = float(np.interp(x, wd["comp_mm"], wd["set_mm"]))
                ax.plot([x], [F], "o", color=SERIES[1], ms=5)
                left = F >= 1.0
                ax.annotate(f"{F:g} N：夾進 {x:.1f} mm（殘留 {sset:.1f}）", (x, F), xytext=(-8, 6) if left else (8, -4),
                            textcoords="offset points", ha="right" if left else "left", fontsize=8.5, color=INK2)
        ax.set_xlabel("用夾爪軟墊從兩側夾，夾進 (mm)"); ax.set_ylabel("單邊夾力 (N)")
        ax.set_title("② 從兩側夾（夾爪大小的墊子）", loc="left", fontsize=11, color=INK)
        ax = axs[2]
        ax.plot(wd["comp_mm"], wd["set_mm"], color=SERIES[2], lw=2)
        ax.axhline(CRUSH_MM, color=INK2, ls=":", lw=1.2)
        ax.text(max(wd["comp_mm"]), CRUSH_MM + 0.1, f"夾散門檻 {CRUSH_MM:g} mm（暫定）", color=INK2, fontsize=8.5,
                va="bottom", ha="right")
        x = first_cross(wd["comp_mm"], wd["set_mm"], CRUSH_MM)
        if x is not None:
            ax.plot([x], [CRUSH_MM], "o", color=SERIES[2], ms=5)
            ax.annotate(f"夾進 {x:.1f} mm 就超過", (x, CRUSH_MM), xytext=(8, -14), textcoords="offset points",
                        fontsize=8.5, color=INK2)
        ax.set_xlabel("用夾爪軟墊從兩側夾，夾進 (mm)"); ax.set_ylabel("放開後寬度少掉 (mm)")
        ax.set_title("③ 夾完放開，寬度永久少多少", loc="left", fontsize=11, color=INK)
    for a_ in (np.atleast_1d(axs)):
        a_.set_axisbelow(True)
    fig.suptitle(f"小球壽司（54 顆）對壓縮實驗擬合：E={mat['E']:.3g} Pa，降伏 ({mat['sy0']:.3g}, {mat['sy1']:.3g}, "
                 f"{mat['sy2']:.3g}) Pa，抗拉 {mat['st']:.3g} Pa", x=0.01, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


def load_df(df_dir):
    """results_balls_DF/<model>_<own|rule>/v<speed>/episodes.csv -> rows with group D/F/D_rule/F_rule"""
    rows = []
    done = {f.parent for f in Path(df_dir).glob("*_*/v*/episodes.csv")}
    # runs still going: read the per-episode lines of their logs ("[k] t=.. v=.. seed=.. -> OK|fail ...")
    for log in sorted(Path(df_dir).glob("*_*/v*.log")):
        if log.with_suffix("") in done:
            continue
        name = log.parent.name
        mode = name.rsplit("_", 1)[1]
        var = "D" if "_D_" in name else "F"
        for line in open(log, encoding="utf-8", errors="replace"):
            m = re.match(r"\[\d+\] t=[\d.]+ v=([\d.]+) seed=(\d+) -> (\S+)", line)
            if m:
                fail = "" if m.group(3) == "OK" else m.group(3)
                rows.append(dict(success=fail == "", fail=fail, belt_speed=float(m.group(1)), seed=m.group(2),
                                 group=var + ("_rule" if mode == "rule" else ""), model=name, partial=True))
    for f in sorted(Path(df_dir).glob("*_*/v*/episodes.csv")):
        rs = list(csv.DictReader(open(f, encoding="utf-8")))
        mode = f.parent.parent.name.rsplit("_", 1)[1]
        var = "D" if "_D_" in f.parent.parent.name else "F"
        for r in rs:
            r["success"] = r["success"] == "True"
            r["belt_speed"] = float(r["belt_speed"])
            r["group"] = var + ("_rule" if mode == "rule" else "")
            r["model"] = f.parent.parent.name
        rows += rs
    return rows


DF_ZH = {"D": "D 學停手", "F": "F 學停手", "D_rule": "D＋力規則", "F_rule": "F＋力規則"}


def fig_all(rows, df_rows, out):
    """every group at each belt speed: best scripted setting of A / B / C, teacher, and D / F"""
    items = [(GROUP_ZH[g].split("（")[0] + "\n" + best(rows, g) if g != "teacher" else "老師", g, rows)
             for g in ("A", "B", "C", "teacher") if best(rows, g)]
    items += [(DF_ZH[g], g, df_rows) for g in ("D", "F", "D_rule", "F_rule") if any(r["group"] == g for r in df_rows)]
    fig, ax = plt.subplots(figsize=(9.6, 4.3))
    wbar = 0.26
    for k, (sp, col) in enumerate(zip(SPEEDS, RAMP3)):
        ys, errs = [], []
        for _, g, src in items:
            rs = [r for r in src if r["group"] == g and abs(r["belt_speed"] - sp) < 1e-9
                  and (g not in ("A", "B", "C") or r["setting"] == best(rows, g))]
            if g in ("D", "F", "D_rule", "F_rule"):         # mean over training seeds, range as error bar
                per = defaultdict(list)
                for r in rs:
                    per[r["model"]].append(r)
                vals = [rate(v) for v in per.values()]
                ys.append(np.mean(vals) if vals else np.nan)
                errs.append((np.mean(vals) - min(vals), max(vals) - np.mean(vals)) if len(vals) > 1 else (0, 0))
            else:
                ys.append(rate(rs)); errs.append((0, 0))
        x = np.arange(len(items)) + (k - 1) * wbar
        e = np.array(errs).T
        ax.bar(x, ys, wbar, color=col, edgecolor=SURFACE, lw=1.5, label=f"輸送帶 {sp:.2f} m/s",
               yerr=e if e.any() else None, error_kw=dict(ecolor=INK2, lw=1, capsize=2))
        for xi, yi in zip(x, ys):
            if np.isfinite(yi):
                ax.text(xi, yi + 1, f"{yi:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([n for n, _, _ in items], fontsize=8.5)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("成功率 (%)"); ax.set_ylim(0, 105)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=9)
    sub = f"夾散門檻 {CRUSH_MM:g} mm；腳本組取各自最好的設定（三種速度合計最高），每格 50 回合"
    if df_rows:
        cnt = defaultdict(int)
        for r in df_rows:
            cnt[(r["model"], r["belt_speed"])] += 1
        lo, hi = min(cnt.values()), max(cnt.values())
        part = any(r.get("partial") for r in df_rows)
        if part or lo != hi or lo != 50:
            sub += (f"；D／F 每格 {lo}–{hi} 回合" if lo != hi else f"；D／F 每格 {lo} 回合") + ("（還在跑，中間結果）" if part else "")
        else:
            sub = sub.replace("每格 50 回合", "每格 50 回合（D／F 同）")
        if len({r["model"] for r in df_rows}) > 4:
            sub += "；多個訓練種子時誤差線＝最小到最大"
        else:
            sub += "；D／F 只訓練 1 個種子"
    finish(ax, fig, out, "小球壽司：所有組別", sub)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--df-dir", default=None, help="results_balls_DF: add the learned groups (fig5)")
    ap.add_argument("--press", action="store_true", help="dir holds press_curve.json: draw the press-fit figure only")
    ap.add_argument("--crush-set", type=float, default=None,
                    help="mm, threshold drawn on the figures (default: the rows' crush_set_mm, else 2.5 = old runs)")
    a = ap.parse_args()
    global CRUSH_MM
    if a.crush_set is not None:
        CRUSH_MM = a.crush_set
    if a.press:
        out = Path(a.out or a.dir); out.mkdir(parents=True, exist_ok=True)
        fig_press(Path(a.dir) / "press_curve.json", out / "balls_fig0_press_fit.png")
        return
    rows = load(a.dir)
    if a.crush_set is None:
        CRUSH_MM = float(rows[0]["crush_set_mm"]) if rows and rows[0].get("crush_set_mm") else 2.5
    out = Path(a.out or a.dir)
    out.mkdir(parents=True, exist_ok=True)
    fig_w(rows, out / "balls_fig1_success_vs_w.png")
    if any(r["group"] == "C" for r in rows):
        fig_F(rows, out / "balls_fig2_success_vs_F.png")
    fig_fail(rows, out / "balls_fig3_fail_breakdown.png")
    if (Path(a.dir) / "rescore.csv").exists():
        fig_rule(a.dir, rows, out / "balls_fig4_rule_sensitivity.png")
    df_rows = load_df(a.df_dir) if a.df_dir else []
    fig_all(rows, df_rows, out / "balls_fig5_all_groups.png")


if __name__ == "__main__":
    main()

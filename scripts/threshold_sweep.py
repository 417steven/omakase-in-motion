"""Every group under every 夾散 threshold (permanent width set 1-5 mm), ball sushi.

A / B / C and the trained D / F models do not react to the threshold, so their episodes are
re-scored (balls_rescore.py) and each group's best setting is picked again at every threshold.
The teacher stops closing at 0.6 x the threshold, so it is RE-RUN at each one:

  for L in 1 1.5 2 4 5; do python scripts/eval_balls.py --group teacher --crush-set $L \
      --out results_balls/eval_teacher${L}mm; done           # server7, ~35 s each

  python scripts/threshold_sweep.py                          # anywhere, no MuJoCo

Writes <out>/thresholds.csv (one row per threshold x group) and balls_fig6_threshold_sweep.png.
D / F were trained on demos that passed the 2.5 mm rule; re-training per threshold is not done.
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

from balls_rescore import SET_LEVELS_MM, read, rescore_rows
from plot_fragile import GRID, INK, INK2, REF, SERIES, plt  # noqa: F401

SPEEDS = ("0.05", "0.1", "0.15")
ZH = {"A": "A 固定開口（無軟墊）", "B": "B 固定開口（有軟墊）", "C": "C 力的規則", "teacher": "老師（每個門檻重跑）",
      "D": "D 學停手", "D_rule": "D＋力規則", "F": "F 學停手", "F_rule": "F＋力規則"}
FAIL_ZH = {"crushed": "夾散", "pushed": "推裂", "missed": "沒夾到", "dropped": "掉了", "place_bad": "放壞",
           "off_plate": "沒放進盤子"}


def pct(rs):
    return 100.0 * sum(r["success"] == "True" for r in rs) / len(rs) if rs else float("nan")


def summarize(level, group, setting, rs):
    sp = {v: pct([r for r in rs if r["belt_speed"] == v]) for v in SPEEDS}
    fails = Counter(r["fail"] for r in rs if r["fail"])
    return dict(set_mm=level, group=group, setting=setting, n=len(rs), success=round(pct(rs), 1),
                **{f"v{v}": round(sp[v], 1) for v in SPEEDS},
                top_fails="、".join(f"{FAIL_ZH.get(k, k)} {n}" for k, n in fails.most_common(3)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="results_balls/eval", help="A/B/C/teacher run (teacher at 2.5 mm)")
    ap.add_argument("--teacher", default="results_balls/eval_teacher{L}mm/episodes.csv")
    ap.add_argument("--df", default="results_balls_DF", help="D/F runs: <model>_<own|rule>/v*/episodes.csv")
    ap.add_argument("--out", default=None, help="default results_balls/thresholds[_nopieces]")
    ap.add_argument("--no-pieces", action="store_true",
                    help="breaking into pieces is not 夾散 by itself; only the permanent set counts "
                         "(re-scoring only: episodes that did tear keep their torn physics)")
    a = ap.parse_args()
    pieces = not a.no_pieces
    out = Path(a.out or ("results_balls/thresholds" + ("" if pieces else "_nopieces")))
    out.mkdir(parents=True, exist_ok=True)

    base = read(Path(a.eval) / "episodes.csv")
    df_files = sorted(Path(a.df).glob("*_*/v*/episodes.csv")) if a.df else []
    table = []
    for L in SET_LEVELS_MM:
        rows = [dict(r) for r in base if r["group"] != "teacher"]
        tp = Path(a.teacher.format(L=f"{L:g}"))
        if tp.exists():
            rows += [r for r in read(tp) if r["group"] == "teacher"]
        elif L == 2.5:                                   # the base run's teacher used 2.5 mm
            rows += [dict(r) for r in base if r["group"] == "teacher"]
        else:
            print(f"  {L:g} mm: no teacher run ({tp}), teacher left out")
        rescore_rows(rows, L, pieces)
        by = defaultdict(list)
        for r in rows:
            by[(r["group"], r["setting"])].append(r)
        for g in ("A", "B", "C", "teacher"):
            cands = [s for (gg, s) in by if gg == g]
            if cands:
                s = max(cands, key=lambda s: pct(by[(g, s)]))
                table.append(summarize(L, g, s, by[(g, s)]))
        dfby = defaultdict(list)
        for p in df_files:
            model = p.parent.parent.name
            g = ("D" if "_D_" in model else "F") + ("_rule" if model.endswith("_rule") else "")
            dfby[(g, model.rsplit("_", 1)[0])] += rescore_rows(read(p), L, pieces)
        for (g, model), rs in sorted(dfby.items()):
            table.append(summarize(L, g, model, rs))

    with open(out / "thresholds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader(); w.writerows(table)
    for t in table:
        print(f"{t['set_mm']:>4g} mm  {t['group']:8s} {t['setting']:22s} {t['success']:5.1f}%  "
              f"({t['v0.05']:.0f}/{t['v0.1']:.0f}/{t['v0.15']:.0f})  {t['top_fails']}")
    plot(table, out / "balls_fig6_threshold_sweep.png", pieces)


def best_settings_text(table):
    """'A 開口 20、23、… mm；B …；C 力 0.2、0.3、… N（都是 10 mm/s）' over the thresholds"""
    parts = []
    for g in ("A", "B", "C"):
        ss = [t["setting"] for t in sorted((t for t in table if t["group"] == g), key=lambda t: t["set_mm"])]
        if g in ("A", "B"):
            vals = [m.group(1) if (m := re.match(r"w=([\d.]+)mm$", x)) else x for x in ss]
            parts.append(f"{g} 開口 " + "、".join(vals) + " mm")
        else:
            ms = [re.match(r"F=([\d.]+)N,v=([\d.]+)mm/s", x) for x in ss]
            vs = {m.group(2) for m in ms if m}
            parts.append("C 力 " + "、".join(m.group(1) if m else x for m, x in zip(ms, ss)) + " N"
                         + (f"（都是 {vs.pop()} mm/s）" if len(vs) == 1 else "（閉合速度見 thresholds.csv）"))
    return "；".join(parts)


def plot(table, path, pieces=True):
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.6), sharey=True)
    styles = {"A": (SERIES[0], "-"), "B": (SERIES[1], "-"), "C": (SERIES[2], "-"), "teacher": (REF, "--"),
              "D": (SERIES[3], "-"), "D_rule": (SERIES[3], "--"), "F": (SERIES[4], "-"), "F_rule": (SERIES[4], "--")}
    panels = ((axs[0], ("A", "B", "C", "teacher"), "腳本組（每個門檻各自挑最好的設定）"),
              (axs[1], ("C", "D", "D_rule", "F", "F_rule"), "學習組 D／F（C 當參考）"))
    for ax, groups, title in panels:
        for g in groups:
            pts = sorted((t["set_mm"], t["success"], t["setting"]) for t in table if t["group"] == g)
            if not pts:
                continue
            col, ls = styles[g]
            ref = ax is axs[1] and g == "C"
            ax.plot([p[0] for p in pts], [p[1] for p in pts], ls if not ref else ":", marker="o", ms=4.5, lw=2,
                    color=col, alpha=0.45 if ref else 1, label=ZH[g] + ("（參考）" if ref else ""))
        ax.axvspan(2.45, 3.05, color=GRID, alpha=0.6, lw=0, zorder=0)
        ax.set_xticks(SET_LEVELS_MM); ax.set_xticklabels([f"{L:g}" for L in SET_LEVELS_MM])
        ax.set_xlabel("夾散門檻：寬度永久變形超過幾 mm 算夾散")
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_ylim(-3, 103); ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    axs[0].set_ylabel("成功率 (%)，三種輸送帶速度合計")
    fig.suptitle("小球壽司：一個個門檻測試（灰底＝之前用過的 2.5 和 3 mm）"
                 + ("" if pieces else "；裂成兩塊不算夾散，只看永久變形"), x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.905, "每點 150 回合。A／B／C、D／F 同一批回合重新判分；老師每個門檻重跑（它停在門檻的 0.6 倍）；"
             "D／F 是用 2.5 mm 篩過的示範訓練的", fontsize=9, color=INK2)
    fig.text(0.01, 0.015, "各門檻最好的設定（1→5 mm）：" + best_settings_text(table), fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()

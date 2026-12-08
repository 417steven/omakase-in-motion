"""Press-test curves of several ball-sushi models against the team's real press test.

  python scripts/plot_press_compare.py results_balls/press_curve.json:"54 顆（擬合）" \
      results_balls/n200/press_curve.json:"200 顆（同材料）" --out results_balls/n200/press_compare.png

Each input is a press_curve.json written by press_balls.py --show (optionally :label).
Panel 1: press from the top, as the real test (real trials as dots); panel 2/3: the gripper-pad
squeeze across the width (force, permanent set) when the json has it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from plot_fragile import GRID, INK, INK2, SERIES, plt  # noqa: F401


def rmse_vs_real(c):
    s, r = c["sim"], c["real"]
    if not s["delta_mm"]:
        return None
    F = np.interp(r["grid_mm"], s["delta_mm"], s["force_N"])
    return float(np.sqrt(np.mean((F - np.asarray(r["F_mean"])) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("curves", nargs="+", help="press_curve.json[:label]")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="小球壽司：小球數量和實測壓縮曲線")
    a = ap.parse_args()
    items = []
    for spec in a.curves:
        path, _, label = spec.partition(":")
        c = json.loads(Path(path).read_text(encoding="utf-8"))
        items.append((label or Path(path).parent.name, c))
    has_w = any(c.get("width") for _, c in items)
    fig, axs = plt.subplots(1, 3 if has_w else 1, figsize=(15 if has_w else 6, 4.5))
    axs = np.atleast_1d(axs)
    real = items[0][1]["real"]
    ax = axs[0]
    for k, (tr, v) in enumerate(real["raw"].items()):
        ax.plot(v["d"], v["F"], "o", ms=2.3, color="#c9c8c3", mec="none", label="實測（三次）" if k == 0 else None)
    ax.plot(real["grid_mm"], real["F_mean"], color=INK, lw=2.2, label=f"實測平均（殘留 {real['set_mm']:.1f} mm）")
    for (label, c), col in zip(items, SERIES):
        s = c["sim"]
        if not s["delta_mm"]:
            continue
        e = rmse_vs_real(c)
        ax.plot(s["delta_mm"], s["force_N"], color=col, lw=1.8,
                label=f"{label}：誤差 {e:.2f} N，殘留 {s['set_mm']:.1f} mm" + (f"，{s['pieces']} 塊" if s.get("pieces", 1) > 1 else ""))
    ax.set_xlim(0, 14); ax.set_ylim(0, 15.5)
    ax.set_xlabel("從上往下壓的變形量 (mm)"); ax.set_ylabel("總力 (N)")
    ax.set_title("① 從上壓（跟組員的實驗一樣）", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    if has_w:
        for (label, c), col in zip(items, SERIES):
            w = c.get("width")
            if not w:
                continue
            axs[1].plot(w["comp_mm"], w["force_N"], color=col, lw=1.8, label=label)
            axs[2].plot(w["comp_mm"], w["set_mm"], color=col, lw=1.8, label=label)
        axs[1].set_xlabel("用夾爪軟墊從兩側夾，夾進 (mm)"); axs[1].set_ylabel("單邊夾力 (N)")
        axs[1].set_title("② 從兩側夾（模型推算，沒有實測）", loc="left", fontsize=11, color=INK)
        axs[2].set_xlabel("用夾爪軟墊從兩側夾，夾進 (mm)"); axs[2].set_ylabel("放開後寬度少掉 (mm)")
        axs[2].set_title("③ 夾完放開，寬度永久少多少", loc="left", fontsize=11, color=INK)
        for ax in axs[1:]:
            ax.legend(frameon=False, fontsize=8, loc="upper left")
    for ax in axs:
        ax.set_axisbelow(True)
    fig.suptitle(a.title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print("wrote", out)
    for label, c in items:
        s = c["sim"]
        print(f"{label}: rmse {rmse_vs_real(c)} set {s['set_mm']} pieces {s.get('pieces')} broken {s.get('broken')}")


if __name__ == "__main__":
    main()

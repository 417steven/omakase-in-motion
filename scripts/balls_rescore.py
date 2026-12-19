"""Re-score ball-sushi episodes under another 夾散 rule, without MuJoCo (runs on any machine).

The rule (BallSushiEnv): 夾散 = permanent width set > set_mm, or (optionally) the sushi in >= 2
pieces, while held or before it was lifted; damage after it fell out of the fingers = 掉了.
Every episode logs the first time each set level (1-5 mm) and "in pieces" happened, so any level in
omakase.balls.SET_LEVELS_MM can be applied afterwards.

  # scripted groups (A/B/C/teacher): rows re-scored, teacher rows replaced by a run at the new level
  python scripts/balls_rescore.py --set 3 results_balls/eval results_balls/eval_3mm \
      --replace teacher=results_balls/eval_teacher3mm/episodes.csv
  # learned groups: every */v*/episodes.csv under the folder
  python scripts/balls_rescore.py --set 3 results_balls_DF results_balls_DF_3mm

The teacher has to be RE-RUN, not re-scored: it stops closing at 0.6 x the threshold.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

SET_LEVELS_MM = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)   # same as omakase.balls.SET_LEVELS_MM
FAIL_ZH = {"": "成功", "pushed": "推裂", "crushed": "夾散", "missed": "沒夾到",
           "dropped": "掉了", "place_bad": "放壞", "off_plate": "沒放進盤子"}


def _true(x):
    return x in (True, "True", "true", 1, "1")


def _num(x):
    return None if x in (None, "") else float(x)


def reclassify(r, set_mm=3.0, pieces=True):
    """the plan's failure order with another 夾散 rule (needs the t_* columns of BallSushiEnv);
    works on rows in memory and rows read back from episodes.csv.
    set_mm=None, pieces=False: no 夾散 at all (the sushi only deforms; how much is measured, not judged)"""
    ev = [] if set_mm is None else [(_num(r.get(f"t_set_{set_mm:g}mm")), _true(r.get(f"t_set_fell_{set_mm:g}mm")))]
    if pieces:
        ev.append((_num(r.get("t_pieces")), _true(r.get("t_pieces_fell"))))
    ev = sorted((t, fell) for t, fell in ev if t is not None)
    broken_t = ev[0][0] if ev else None
    by_grip = bool(ev) and not ev[0][1]                 # fell and burst = dropped, as BallSushiEnv
    place_t = _num(r["place_t"])
    if _true(r["pushed"]):
        return "pushed"
    if by_grip and (place_t is None or broken_t < place_t):
        return "crushed"
    if not _true(r["lifted"]):
        return "missed"
    if r["release_t"] in (None, ""):
        return "off_plate" if _true(r["in_gripper_end"]) else "dropped"
    if not _true(r["held_at_release"]):
        return "dropped"
    if broken_t is not None or _true(r["in_gripper_end"]):
        return "place_bad"
    if not _true(r["placed"]):
        return "off_plate"
    return ""


def on_plate(r):
    """Steven 2026-12-19: success = the sushi ends up on the plate in one piece, however it got
    there (it may slide out of the fingers just before the release)"""
    return _true(r["placed"]) and not _true(r["in_gripper_end"]) and (_num(r.get("pieces")) or 1) <= 1


def rescore_rows(rows, set_mm, pieces=True, plate=False):
    """pieces=False: breaking into pieces is not 夾散 by itself (only the permanent set counts);
    plate=True: success = on_plate(r), otherwise the failure the normal rule gives (off_plate if none)"""
    for r in rows:
        f = reclassify(r, set_mm, pieces)
        if plate:
            f = "" if on_plate(r) else (f or "off_plate")
        r["fail"], r["fail_zh"], r["success"] = f, FAIL_ZH[f], str(f == "")
        r["crush_set_mm"] = set_mm
    return rows


def read(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def write_rescore(p, rows):
    """success of every setting under every rule (as eval_balls.py writes it)"""
    by = defaultdict(list)
    for r in rows:
        by[(r["group"], r["setting"], r["belt_speed"])].append(r)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["group", "setting", "belt_speed", "set_mm", "pieces_count_as_crushed", "success"])
        for (g, s, v), rs in sorted(by.items()):
            for lv in SET_LEVELS_MM:
                for pc in (True, False):
                    w.writerow([g, s, v, lv, pc, round(sum(reclassify(r, lv, pc) == "" for r in rs) / len(rs), 3)])
            # only falling into pieces is 夾散 (the r3_082 rerun, 2026-12-17: that sushi keeps any dent)
            w.writerow([g, s, v, "none", True, round(sum(reclassify(r, None, True) == "" for r in rs) / len(rs), 3)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="results folder: <src>/episodes.csv, or */v*/episodes.csv below it")
    ap.add_argument("dst")
    ap.add_argument("--set", default="3", help="mm, 夾散 = permanent set > this (or in pieces); "
                    "'none' = only falling into pieces is 夾散 (the set is measured, not judged)")
    ap.add_argument("--replace", nargs="*", default=[], metavar="GROUP=CSV",
                    help="drop GROUP's rows and take them from CSV (a run at the new level)")
    ap.add_argument("--plate", action="store_true",
                    help="success = the sushi ends on the plate in one piece (Steven, 2026-12-19)")
    a = ap.parse_args()
    a.set = None if a.set.lower() == "none" else float(a.set)
    if a.set is not None and a.set not in SET_LEVELS_MM:
        ap.error(f"--set must be 'none' or one of the logged levels {SET_LEVELS_MM}")
    src, dst = Path(a.src), Path(a.dst)
    top = src / "episodes.csv"
    files = [top] if top.exists() else sorted(src.glob("*/v*/episodes.csv"))
    for p in files:
        rows = read(p)
        for spec in a.replace:
            g, csv_path = spec.split("=", 1)
            rows = [r for r in rows if r["group"] != g] + [r for r in read(csv_path) if r["group"] == g]
        rows = rescore_rows(rows, a.set, plate=a.plate)
        out = dst / p.relative_to(src)
        write(out, rows)
        if p == top:
            write_rescore(dst / "rescore.csv", rows)
        n = len(rows)
        print(f"{out}: {n} rows, success {sum(r['success'] == 'True' for r in rows)}/{n}")


if __name__ == "__main__":
    main()

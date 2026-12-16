"""Press video of the best material after every round of a press_fit_queue.py fit (2026-12-10).

Waits for round r to end (round{r+1}.json written, or "all rounds done" in the coordinator log for the
last round), copies the fit's press_fit.json to <fit>/videos/round{r}_best.json, and renders the press
video of that material with the fit's own lattice, step and contact stiffness (press_video.py render).
A round whose best is the same job as the round before reuses that video. Compose the videos on a
machine with matplotlib (press_video.py compose --out <fit>/videos/round{r}_<job>/press_video).

  MUJOCO_GL=egl python -u scripts/fit_video_watch.py --fit results_balls/fit_loafD_c --rounds 3 \
      --log results_balls/fit_loafD_c_coord.log > results_balls/fit_loafD_c_videos.log 2>&1

--past (fits already over): the best of rounds 1..r by the fitter's score, for every round r that has
results, rendered side by side (one process per video), e.g.
  MUJOCO_GL=egl python -u scripts/fit_video_watch.py --past --fit results_balls/fit_loafD
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def round_over(fit: Path, r: int, rounds: int, log: Path) -> bool:
    if r < rounds:
        return (fit / f"round{r + 1}.json").exists()
    return log.exists() and "all rounds done" in log.read_text(encoding="utf-8", errors="replace")


def render_cmd(pf, snap, out, test="disk"):
    env = dict(os.environ)
    if pf.get("contact_tc"):
        env["PRESS_CONTACT_TC"] = repr(float(pf["contact_tc"]))
    cmd = [sys.executable, "-u", str(ROOT / "scripts" / "press_video.py"), "render",
           "--nigiri", *[f"{x:g}" for x in pf["lattice"]["nigiri"]],
           "--timestep", repr(pf["timestep"]), "--speed", repr(pf["speed"]),
           "--mat", str(snap), "--out", str(out), "--test", test]
    return cmd, env


def past(fit: Path, only=None):
    sys.path.insert(0, str(ROOT / "scripts"))
    from press_fit_queue import score
    cfg = json.loads((fit / "config.json").read_text(encoding="utf-8"))
    res = []
    for p in sorted((fit / "results").glob("*.json")):
        try:
            res.append(json.loads(p.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            pass
    res = [x for x in res if score(x) is not None]
    vids = fit / "videos"
    vids.mkdir(exist_ok=True)
    procs, seen = [], {}
    for r in sorted({x["round"] for x in res}):
        if only and r not in only:
            continue
        b = min((x for x in res if x["round"] <= r), key=score)
        b = dict(b, score=score(b))
        pf = dict(material=b["material"], lattice=dict(nigiri=b.get("nigiri") or cfg["nigiri"]),
                  timestep=b["timestep"], speed=b["speed"], contact_tc=b.get("contact_tc") or cfg.get("contact_tc"),
                  best=b, tests=b.get("tests") or cfg.get("tests"))
        snap = vids / f"round{r}_best.json"
        snap.write_text(json.dumps(pf), encoding="utf-8")
        out = vids / f"round{r}_{b['job']}" / "press_video"
        print(f"{time.ctime()} {fit.name} round {r}: best {b['job']} score {b['score']:.3f} F13 {b.get('F13_N'):.2f} "
              f"set {b['info']['set_mm']:.2f} rmse {b['info']['rmse_N']:.2f} -> {out}", flush=True)
        if b["job"] in seen:
            (vids / f"round{r}_same_as_round{seen[b['job']]}.txt").write_text(b["job"], encoding="utf-8")
            print(f"{time.ctime()} {fit.name} round {r}: same best as round {seen[b['job']]}, no new video", flush=True)
            continue
        seen[b["job"]] = r
        for t in pf.get("tests") or cfg.get("tests") or ["disk"]:      # joint fit (2026-12-15): a video per test
            cmd, env = render_cmd(pf, snap, out if t == "disk" else out.with_name(f"press_video_{t}"), t)
            procs.append((r, time.time(), subprocess.Popen(cmd, env=env, cwd=ROOT)))
    for r, t0, p in procs:
        p.wait()
        print(f"{time.ctime()} {fit.name} round {r}: render exit {p.returncode} {time.time() - t0:.0f} s", flush=True)
    print(f"{time.ctime()} {fit.name}: all videos done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True, help="the fit's --out directory")
    ap.add_argument("--past", action="store_true", help="a fit that is over: per-round bests from its results")
    ap.add_argument("--rounds", type=int, help="watch mode: the fit's --rounds")
    ap.add_argument("--log", help="watch mode: the coordinator's log")
    ap.add_argument("--first", type=int, default=1, help="first round to make a video of")
    ap.add_argument("--only", type=int, nargs="+", default=None, help="past mode: only these rounds")
    a = ap.parse_args()
    if a.past:
        return past(ROOT / a.fit, a.only)
    fit, log = ROOT / a.fit, ROOT / a.log
    vids = fit / "videos"
    vids.mkdir(exist_ok=True)
    prev = None
    for r in range(a.first, a.rounds + 1):
        while not round_over(fit, r, a.rounds, log):
            time.sleep(60)
        time.sleep(5)                                   # let summary() finish writing press_fit.json
        snap = vids / f"round{r}_best.json"
        shutil.copyfile(fit / "press_fit.json", snap)
        pf = json.loads(snap.read_text(encoding="utf-8"))
        b = pf["best"]
        out = vids / f"round{r}_{b['job']}" / "press_video"
        print(f"{time.ctime()} round {r}: best {b['job']} score {b['score']:.3f} F13 {b.get('F13_N'):.2f} "
              f"set {b['info']['set_mm']:.2f} rmse {b['info']['rmse_N']:.2f} -> {out}", flush=True)
        if prev is not None and prev[0] == b["job"]:
            (vids / f"round{r}_same_as_round{prev[1]}.txt").write_text(b["job"], encoding="utf-8")
            print(f"{time.ctime()} round {r}: same best as round {prev[1]}, no new video", flush=True)
            continue
        for t in pf.get("tests") or ["disk"]:                     # joint fit (2026-12-15): a video per test
            cmd, env = render_cmd(pf, snap, out if t == "disk" else out.with_name(f"press_video_{t}"), t)
            t0 = time.time()
            p = subprocess.run(cmd, env=env, cwd=ROOT)
            print(f"{time.ctime()} round {r} {t}: render exit {p.returncode} {time.time() - t0:.0f} s", flush=True)
        prev = (b["job"], r)
    print(f"{time.ctime()} all videos done", flush=True)


if __name__ == "__main__":
    main()

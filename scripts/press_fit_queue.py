"""Material fit to the team's press test, spread over several machines through a job queue on the NAS
(2026-12-09). Same press protocol and loss as press_balls.py (run_press, loss); no tensile break
(st = 1e12, the "notear" fit). Used instead of the GPU fitter: with 1000+ balls (3500+ dof)
mujoco_warp spends ~2 s per step on a dense factorisation, ~130x slower than one CPU core.

One coordinator writes a round of jobs, any number of workers on any machines take them (atomic
rename of the job file), the coordinator waits for all results, then writes the next round around
the best so far. Everything is in files, so a restarted container just starts its process again.

  # coordinator (one, anywhere; also re-queues jobs whose worker vanished)
  python scripts/press_fit_queue.py coord --out results_balls/fit_loafD --rounds 3 --per-round 72 \
      --nigiri 2.5 4 20 -3 1 0 1.2 0 3.0 3.0 3.5 3.75 --timestep 0.00003472222222222222
  # workers (each machine; --procs = parallel runs)
  python scripts/press_fit_queue.py work --out results_balls/fit_loafD --procs 24

Joint fit to both press tests (2026-12-15: the disk and the 25 x 31.5 mm Cello-finger pad):
  python scripts/press_fit_queue.py coord --out results_balls/fit_joint --tests disk tool \
      --mat results_balls/fit_loafD_c/press_fit.json --contact-tc 0.0005 --timestep 3.223454519070822e-05 \
      --nigiri 2.5 4 20 -3 1 0 1.2 0 3.0 3.0 3.5 3.75 --min-done 0.9

Search space, relative to the base material (--mat): E x e, sy0/sy1/sy2 x s x a0/a1/a2. A stiffer
E needs a shorter step (bond-network stability ~ sqrt(E)), so each job gets
dt = timestep * min(1, sqrt(E_base / E)).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import socket
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

# factor ranges (log-uniform in round 1)
FACTORS = dict(e=(0.7, 8.0), s=(1.0, 5.0), a0=(0.3, 3.0), a1=(0.3, 3.0), a2=(0.3, 3.0))
# --tensile (2026-12-10): + tensile yield t = syt in Pa (absolute). fit_loafD round 1 showed force and set
# trade one for the other with compressive yield only (stretched side bonds pull the block back); a
# probe showed tensile yield raises the set but lowers the force, so it needs a higher compressive
# yield with it: s up to 20, hardening shapes down to 0.1; E hardly mattered, so up to 4 only
FACTORS_T = dict(e=(0.7, 4.0), s=(1.0, 20.0), a0=(0.1, 3.0), a1=(0.1, 3.0), a2=(0.1, 3.0), t=(30.0, 3000.0))
# --hardening (2026-12-10): fit_loafD_t round 1 had the same force/set trade-off (a constant tensile yield
# lets the block shear flat at no force); r = tensile yield as a fraction of the compressive yield law,
# hardening with the plastic stretch (BallMaterial.rt)
FACTORS_H = dict(e=(0.7, 4.0), s=(0.5, 20.0), a0=(0.1, 3.0), a1=(0.1, 3.0), a2=(0.1, 3.0), r=(0.03, 1.5))
# --contact-tc (2026-12-10): the trade-off was MuJoCo's soft contacts. Disk, floor and balls at timeconst
# 0.004 on these light balls let the disk sink a few mm into the block, and that springs back on unloading.
# With 0.0005 the same material went from F13 10 N / set 2.8 mm to 50 N / 9.4 mm, so the material must be
# softer: compressive yield only, s down to 0.05
FACTORS_C = dict(e=(0.3, 4.0), s=(0.05, 3.0), a0=(0.1, 3.0), a1=(0.1, 3.0), a2=(0.1, 3.0))
# --tests disk tool (2026-12-15): one material for both press tests, the 8.7 g disk wider than the sushi and
# the 25 x 31.5 mm Cello-finger pad (press_balls.TESTS). Each job runs both; the score is the sum of the two.
# Factors are relative to the hard-contact fit (--mat results_balls/fit_loafD_c/press_fit.json, r3_050), so
# f = 1 is that material and round 1's first job shows how far off it is in the pad test
FACTORS_J = dict(e=(0.25, 4.0), s=(0.2, 5.0), a0=(0.2, 5.0), a1=(0.2, 5.0), a2=(0.2, 5.0))


def base_material(path):
    from omakase.ball_lattice import BallMaterial
    mat = BallMaterial()
    j = json.loads((ROOT / path).read_text(encoding="utf-8"))
    mat = replace(mat, **{k: v for k, v in j.get("material", j).items() if k in asdict(mat)})
    return replace(mat, st=1e12)


def material_of(base, f):
    return replace(base, E=base.E * f["e"], sy0=base.sy0 * f["s"] * f["a0"], sy1=base.sy1 * f["s"] * f["a1"],
                   sy2=base.sy2 * f["s"] * f["a2"], syt=f.get("t", 1e12), rt=f.get("r", 0.0))


def dirs(out):
    d = {k: out / k for k in ("jobs", "claimed", "results")}
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------------- coordinator
def sample(rng, n, around=None, spread=0.35):
    out = []
    for _ in range(n):
        f = {}
        for k, (lo, hi) in FACTORS.items():
            if around is None:
                f[k] = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
            else:
                c = around[rng.integers(len(around))]["f"][k]
                f[k] = float(np.clip(c * math.exp(rng.normal(0, spread)), lo, hi))
        out.append(f)
    return out


SET_W = 1.0     # mm of permanent-set error = 1 N of force rmse (press_balls.loss uses 0.3; the set is
                # how the project judges damage, so it must not be traded away for the force curve)


def score(r):
    """ranking used by the coordinator: rmse + 2 rel + SET_W * set error (+5 if it broke)"""
    i = r.get("info") or {}
    if r.get("loss") is None or i.get("rmse_N") is None or i.get("set_err_mm") is None:
        return None
    return i["rmse_N"] + 2.0 * i["rel"] + SET_W * i["set_err_mm"] + (5.0 if (i.get("pieces") or 1) >= 2 else 0.0)


def load_results(d):
    res = []
    for p in sorted(d["results"].glob("*.json")):
        try:
            res.append(json.loads(p.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            pass
    return res


def summary(out, d, base, args):
    res = [dict(r, score=score(r)) for r in load_results(d)]
    res = [r for r in res if r["score"] is not None]
    res.sort(key=lambda r: r["score"])
    if not res:
        return None
    best = res[0]
    mat = material_of(base, best["f"])
    (out / "press_fit.json").write_text(json.dumps(dict(
        material=asdict(mat), lattice=dict(nigiri=args.nigiri), timestep=best["timestep"], speed=args.speed,
        contact_tc=args.contact_tc, tests=args.tests,
        best=best, n_runs=len(res), top10=[dict(job=r["job"], score=r["score"], loss=r["loss"], info=r["info"], F13_N=r.get("F13_N"), f=r["f"])
                     for r in res[:10]], set_weight=SET_W),
        indent=1), encoding="utf-8")
    with open(out / "runs.csv", "w", encoding="utf-8") as fh:
        keys = list(FACTORS) + ["E", "sy0", "sy1", "sy2", "syt", "rt", "timestep", "loss", "rmse_N", "rel", "set_mm", "F13_N",
                                "wall_s", "host", "job", "score"]
        extra = [f"{k}_{t}" for t in args.tests for k in ("rmse_N", "set_mm")] + (["F14_N_tool"] if len(args.tests) > 1 else [])
        fh.write(",".join(keys + extra) + "\n")
        for r in res:
            m = r["material"]
            row = [r["f"].get(k) for k in FACTORS] + [m["E"], m["sy0"], m["sy1"], m["sy2"], m.get("syt"), m.get("rt"), r["timestep"], r["loss"],
                                                 r["info"].get("rmse_N"), r["info"].get("rel"), r["info"].get("set_mm"),
                                                 r.get("F13_N"), r.get("wall_s"), r.get("host"), r["job"], r["score"]]
            row += [r["info"].get(k) for k in extra[:-1]] + [r.get("F14_N_tool")] if len(args.tests) > 1 else []
            fh.write(",".join("" if v is None else (f"{v:.6g}" if isinstance(v, float) else str(v)) for v in row) + "\n")
    return best


def coord(args):
    global FACTORS
    if args.tensile:
        FACTORS = FACTORS_T
    if args.hardening:
        FACTORS = FACTORS_H
    if args.contact_tc:
        FACTORS = FACTORS_C
    if len(args.tests) > 1:
        FACTORS = FACTORS_J
    out = ROOT / args.out
    d = dirs(out)
    base = base_material(args.mat)
    (out / "config.json").write_text(json.dumps(dict(vars(args), base=asdict(base), factors=FACTORS), indent=1),
                                     encoding="utf-8")
    for r in range(1, args.rounds + 1):
        manifest = out / f"round{r}.json"
        if not manifest.exists():
            rng = np.random.default_rng(args.seed * 1000 + r)
            if r == 1:
                first = dict(e=1.0, s=1.0, a0=1.0, a1=1.0, a2=1.0)
                if args.tensile:
                    first["t"] = 300.0
                if args.hardening:
                    first["r"] = 0.3
                if len(args.tests) > 1:          # joint fit: half of round 1 near the current material
                    # --around: earlier results (same base material) also tried as they are and sampled near
                    seeds = [dict(f={k_: v for k_, v in json.loads((ROOT / p).read_text(encoding="utf-8"))["f"].items()
                                     if k_ in FACTORS}) for p in args.around]
                    k = args.per_round // 2
                    fs = ([first] + [s_["f"] for s_ in seeds]
                          + sample(rng, k - 1 - len(seeds), around=[dict(f=first)] + seeds, spread=0.5)
                          + sample(rng, args.per_round - k))
                else:
                    fs = [first] + sample(rng, args.per_round - 1)
            else:
                ok = sorted([x for x in load_results(d) if score(x) is not None], key=score)
                top = ok[:max(4, len(ok) // 10)]
                fs = sample(rng, args.per_round, around=top or None, spread=0.4 / r)
            jobs = []
            for i, f in enumerate(fs):
                mat = material_of(base, f)
                dt = args.timestep * min(1.0, math.sqrt(base.E / mat.E))
                name = f"r{r}_{i:03d}"
                job = dict(job=name, round=r, f=f, material=asdict(mat), timestep=dt, speed=args.speed,
                           nigiri=args.nigiri, contact_tc=args.contact_tc, tests=args.tests)
                tmp = d["jobs"] / f".{name}.tmp"
                tmp.write_text(json.dumps(job), encoding="utf-8")
                os.replace(tmp, d["jobs"] / f"{name}.json")
                jobs.append(name)
            manifest.write_text(json.dumps(dict(jobs=jobs, written=time.ctime())), encoding="utf-8")
            print(f"{time.ctime()} round {r}: wrote {len(jobs)} jobs", flush=True)
        jobs = json.loads(manifest.read_text(encoding="utf-8"))["jobs"]
        last, t_last = 0, time.time()
        while True:
            done = {p.stem for p in d["results"].glob(f"r{r}_*.json")}
            left = [j for j in jobs if j not in done]
            # re-queue claims whose worker went away (claimed file not touched for --stale s)
            now = time.time()
            for p in d["claimed"].glob(f"r{r}_*.json"):
                name = p.name.split(".")[0]
                if name in done:
                    continue
                try:
                    age = now - p.stat().st_mtime
                except OSError:                       # the worker finished and removed its claim meanwhile
                    continue
                if age > args.stale:
                    try:
                        os.replace(p, d["jobs"] / f"{name}.json")
                        print(f"{time.ctime()} re-queued stale {p.name}", flush=True)
                    except OSError:
                        pass
            if len(done) != last:
                last, t_last = len(done), time.time()
                best = summary(out, d, base, args)
                print(f"{time.ctime()} round {r}: {len(done)}/{len(jobs)} done; best so far "
                      f"{best['job']} score {best['score']:.3f} F13 {best.get('F13_N')} {best['info']}" if best else "", flush=True)
            if not left:
                break
            # stragglers (2026-12-10: fit_loafD_c round 1 waited 11 h on 8 very stiff jobs at F13 > 1000 N):
            # go on once --min-done of the round is in and nothing new arrived for --lag s; the stragglers
            # keep running and their results still count in the ranking of later rounds
            if len(done) >= args.min_done * len(jobs) and time.time() - t_last > args.lag:
                print(f"{time.ctime()} round {r}: going on without {len(left)} stragglers {left}", flush=True)
                break
            time.sleep(30)
    best = summary(out, d, base, args)
    print(f"{time.ctime()} all rounds done; best {best['job']} score {best['score']:.3f} F13 {best.get('F13_N')} {best['info']} "
          f"-> {out / 'press_fit.json'}", flush=True)


# ----------------------------------------------------------------------------- worker
def run_job(job, real):
    if os.environ.get("PFQ_FAKE"):                            # queue test without MuJoCo: loss = distance to a target
        t = dict(e=3.0, s=2.5, a0=1.0, a1=1.0, a2=1.0)
        L = sum(math.log(job["f"][k] / t[k]) ** 2 for k in t)
        time.sleep(float(os.environ["PFQ_FAKE"]))
        return dict(job, loss=L, info=dict(rmse_N=L, rel=0.0, set_mm=11.0, set_err_mm=0.0, pieces=1.0), F13_N=None, curve=None, wall_s=0.0,
                    host=socket.gethostname(), finished=time.ctime())
    import press_balls as pb
    from omakase.ball_lattice import BallMaterial
    tc = job.get("contact_tc")                           # contact stiffness of disk, floor and balls
    if tc:
        os.environ["PRESS_CONTACT_TC"] = repr(float(tc))
    else:
        os.environ.pop("PRESS_CONTACT_TC", None)
    pb._CACHE.clear()                                    # the cached model was built with the old contacts
    mat = replace(BallMaterial(), **job["material"])
    nig = job["nigiri"]
    n = ["nigiri", *nig[:4], int(nig[4]), *nig[5:]]
    t0 = time.time()
    tests = job.get("tests") or ["disk"]
    out = dict(job)
    Ls, infos = [], {}
    for t in tests:
        res = pb.run_press(mat, n, job["timestep"], job["speed"], test=t)
        L, info = pb.loss(res, real[t])
        info = {k: (float(v) if v is not None else None) for k, v in info.items()}
        Ls.append(L); infos[t] = info
        if res.get("ok") and len(res.get("delta_mm", [])):
            if t == "disk":
                out["F13_N"] = float(np.interp(13.0, res["delta_mm"], res["force_N"]))
            else:
                out[f"F14_N_{t}"] = float(np.interp(14.0, res["delta_mm"], res["force_N"]))
        out["curve" if t == "disk" else f"curve_{t}"] = (dict(
            delta_mm=[round(float(v), 4) for v in res["delta_mm"]],
            force_N=[round(float(v), 4) for v in res["force_N"]]) if res.get("ok") else None)
        if L >= 1e3:                                     # blew up: the other test would not save it
            break
    out.setdefault("F13_N", None)
    if len(tests) == 1:
        info = infos[tests[0]]
    elif len(infos) < len(tests) or any(not i for i in infos.values()):
        info = {}
    else:                                                # sums for the score, each test's own numbers too
        info = {k: sum(infos[t][k] for t in tests) for k in ("rmse_N", "rel", "set_err_mm", "broken")}
        info.update(set_mm=infos["disk"]["set_mm"] if "disk" in infos else None,
                    pieces=max(infos[t]["pieces"] for t in tests))
        for t in tests:
            info.update({f"{k}_{t}": v for k, v in infos[t].items()})
    L = sum(Ls)
    return dict(out, loss=float(L) if L < 1e3 else None, info=info,
                wall_s=round(time.time() - t0, 1), host=socket.gethostname(), finished=time.ctime())


def worker_loop(out_s, wid, stop_after):
    out = Path(out_s)
    d = dirs(out)
    if os.environ.get("PFQ_FAKE"):
        real = None
    else:
        import press_balls as pb
        real = {t: pb.load_real(test=t) for t in pb.TESTS}
    tag = f"{socket.gethostname()}.{os.getpid()}"
    n_done = 0
    idle_since = None
    while stop_after <= 0 or n_done < stop_after:
        took = None
        for p in sorted(d["jobs"].glob("r*.json")):
            dst = d["claimed"] / f"{p.stem}.{tag}.json"
            try:
                os.rename(p, dst)
            except OSError:
                continue
            try:
                os.utime(dst)          # rename keeps the job's write time: mark the claim as fresh at once
            except OSError:
                pass
            took = dst
            break
        if took is None:
            idle_since = idle_since or time.time()
            if time.time() - idle_since > 48 * 3600:      # 2026-12-10: 6 h ran out while a round waited on stragglers
                return
            time.sleep(20)
            continue
        idle_since = None
        job = json.loads(took.read_text(encoding="utf-8"))
        name = job["job"]
        if (d["results"] / f"{name}.json").exists():          # someone finished it already
            took.unlink(missing_ok=True)
            continue
        print(f"{time.ctime()} [{tag} w{wid}] start {name} dt {job['timestep']:.3e}", flush=True)
        # keep the claim fresh while running (the coordinator re-queues claims older than --stale)
        import threading
        alive = threading.Event()

        def touch():
            while not alive.wait(300):
                try:
                    os.utime(took)
                except OSError:
                    pass
        th = threading.Thread(target=touch, daemon=True); th.start()
        try:
            r = run_job(job, real)
        except Exception as e:                                # noqa: BLE001
            r = dict(job, loss=None, info=dict(error=f"{type(e).__name__}: {e}"), F13_N=None, curve=None,
                     host=socket.gethostname(), finished=time.ctime())
        alive.set()
        tmp = d["results"] / f".{name}.{tag}.tmp"
        tmp.write_text(json.dumps(r), encoding="utf-8")
        os.replace(tmp, d["results"] / f"{name}.json")
        took.unlink(missing_ok=True)
        n_done += 1
        print(f"{time.ctime()} [{tag} w{wid}] done {name} loss {r['loss']} {r['info']} F13 {r.get('F13_N')} "
              f"{r.get('wall_s')} s", flush=True)


def work(args):
    out = str(ROOT / args.out)
    ps = [mp.get_context("spawn").Process(target=worker_loop, args=(out, i, args.stop_after)) for i in range(args.procs)]
    for p in ps:
        p.start(); time.sleep(2)
    for p in ps:
        p.join()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("coord", "work"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--nigiri", type=float, nargs="+", default=None)
    ap.add_argument("--mat", default="results_balls/press_fit_notear.json")
    ap.add_argument("--timestep", type=float, default=1 / 28800)
    ap.add_argument("--speed", type=float, default=0.002)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--per-round", type=int, default=72)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stale", type=float, default=1800, help="s without a heartbeat before a claim is re-queued")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--tensile", action="store_true", help="coord: also fit the tensile yield (FACTORS_T)")
    ap.add_argument("--hardening", action="store_true", help="coord: also fit the hardening tensile yield (FACTORS_H)")
    ap.add_argument("--min-done", type=float, default=1.0,
                    help="coord: start the next round once this fraction of the round is done and --lag passed")
    ap.add_argument("--lag", type=float, default=1800.0, help="coord: seconds without a new result before --min-done applies")
    ap.add_argument("--contact-tc", type=float, default=0.0,
                    help="coord: contact timeconst of disk, floor and balls for every job (0 = 0.004, the old soft one)")
    ap.add_argument("--stop-after", type=int, default=0, help="worker: jobs per process (0 = until idle 48 h)")
    ap.add_argument("--tests", nargs="+", default=["disk"], choices=("disk", "tool", "tool29"),
                    help="coord: press tests every job runs (press_balls.TESTS); two or more = joint fit, FACTORS_J")
    ap.add_argument("--around", nargs="*", default=[],
                    help="coord, joint fit: result files (same --mat) whose factors round 1 also tries and samples near")
    args = ap.parse_args()
    if args.mode == "coord":
        if not args.nigiri:
            ap.error("coord needs --nigiri")
        coord(args)
    else:
        work(args)


if __name__ == "__main__":
    main()

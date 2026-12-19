"""Group E: fine-tune D with reinforcement learning (PPO on a residual, 2026-12-08).

D (Diffusion Policy learned from the Oracle teacher) stays frozen; scripts/residual.py adds a
bounded correction (xyz +-3 mm, gripper +-3 units) every HOLD control steps, and PPO trains it on
the ball sushi. Rollouts run in worker processes, each with its own env (rendered: D needs the
front / wrist images) and its own copy of D (--device cpu keeps GPU 0 free for training D / F).

Reward (deformation only, no 夾散 rule, as the current scoring):
    +1      placed on the plate (balls_rescore.reclassify(r, None, False) == "")
    +0.3    lifted but lost later (dropped / off the plate)
    -0.5    pushed the sushi on the belt
    -0.1 x  permanent set in mm (every episode)
    -0.01 x mean squared residual (in units of its limit) per decision: stay near D unless it helps

Training seeds 2_000_000 + i (demos use 0..; the test episodes are 50000+).

  python scripts/rl_residual_D.py outputs/diffusion_oracle_D_s0/checkpoints/last/pretrained_model \
      --mat results_balls/press_fit_notear.json --timestep 0.00010416666666666667 \
      --workers 24 --iters 100 --out outputs/rl_residual_D_s0
  python scripts/rl_residual_D.py <D> --workers 2 --eps 2 --iters 1 --out /tmp/rl_smoke   # smoke test

Writes <out>/residual.pt (latest), residual_itNNN.pt (every --save-every), log.csv (one row per
iteration). Test it with: eval_policy_fragile.py <D> --residual <out>/residual.pt ...
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

import residual as R

_W = {}


def _winit(policy_path, mat_json, timestep, device, nact, ddim, threads, egl, counter, crush_set=0.003):
    """device / egl: comma lists; worker k (in start order) takes entry k mod len, so with
    --device cuda:0,cuda:1,cuda:2 the workers' D inference is spread over three GPUs (one GPU was
    saturated by 16 workers, 2026-12-09); egl gives the matching MUJOCO_EGL_DEVICE_ID for rendering"""
    with counter.get_lock():
        k = counter.value
        counter.value += 1
    devs = device.split(",")
    device = devs[k % len(devs)]
    if egl:
        eg = egl.split(",")
        os.environ["MUJOCO_EGL_DEVICE_ID"] = eg[k % len(eg)]
    torch.set_num_threads(threads)
    from omakase.balls import BallSushiEnv
    from omakase.expert import IK
    from omakase.fragile import FragileObs, NoisyTracker, PadSensor
    from omakase.grasp import GraspController, Teacher
    from omakase.tracker import DecomposedController
    from eval_balls import load_mat, world_kw
    from eval_policy import load_policy
    policy, pre, post, pcfg = load_policy(policy_path, device, None, nact, ddim)
    assert pcfg.output_features["action"].shape[0] == 9, "E fine-tunes D (9-dim decomposed action)"
    env = BallSushiEnv(pad="spring", mat=load_mat(mat_json), render=True, cameras=("front", "wrist"),
                       timestep=timestep, crush_set=crush_set, **world_kw(mat_json))
    env.home_q = GraspController(env, Teacher()).home_q()
    tracker, pad, obsb, ik = NoisyTracker(env), PadSensor(), FragileObs(env), IK(env)
    _W.update(policy=policy, pre=pre, post=post, env=env, tracker=tracker, pad=pad, obsb=obsb,
              ctl=DecomposedController(env, tracker, ik), device=device, net=None)


def _episode(job):
    """one rollout; returns the decisions (x, u, logp, v, r) and the episode result"""
    from omakase.fragile import FragileParams
    from balls_rescore import reclassify
    from eval_fragile import episode_cfg
    from eval_policy_fragile import batch
    seed, speed, weights, deterministic, vel_err = job
    W = _W
    env, tracker, pad, obsb, ctl, policy = W["env"], W["tracker"], W["pad"], W["obsb"], W["ctl"], W["policy"]
    if weights is not None:
        if W["net"] is None:
            W["net"] = R.Residual(weights["n_in"], weights["hid"])
        W["net"].load_state_dict(weights["state_dict"])
    net = W["net"] if weights is not None else None
    rng = np.random.default_rng(seed + 97)
    cfg = episode_cfg(seed, speed)
    fp = FragileParams.sample(np.random.default_rng(seed + 11), t=0.5, vel_err=vel_err)
    obs = env.reset(cfg, fp)
    r0 = np.random.default_rng(seed + 23)
    tracker.reset(np.random.default_rng(r0.integers(1 << 31)))
    pad.reset(np.random.default_rng(r0.integers(1 << 31)))
    obsb.reset(np.random.default_rng(seed + 31))
    ctl.reset()
    policy.reset()
    X, U, LP, V, RW = [], [], [], [], []
    u = np.zeros(len(R.LIM), np.float32)
    grip_max, lift_bonus, d2 = 0.0, False, []
    for k in range(cfg.max_steps):
        tracker.update()
        pad.update(float(env.pad_comp().mean()))
        st = obsb.state(tracker, pad)
        with torch.inference_mode():
            a_pol = W["post"](policy.select_action(W["pre"](batch(st, obs, W["device"]))))
        a_pol = a_pol.squeeze(0).float().cpu().numpy()
        if net is not None and k % R.HOLD == 0:
            x = R.features(st, a_pol, pad.force_est)
            u, lp, v = net.act(x, rng, deterministic)
            X.append(x); U.append(u); LP.append(lp); V.append(v)
            RW.append(-0.01 * float(np.mean(np.clip(u, -1, 1) ** 2)))
        a, _ = R.apply(a_pol, u) if net is not None else (a_pol, None)
        a = ctl(a)
        raw = float(a[6])
        if env.max_lift > 0.03:                      # same release rule as eval_policy_fragile.py
            grip_max = max(grip_max, raw)
            if raw < grip_max - 10:
                env.mark_release()
        obs, _ = env.step(a)
        if RW and not lift_bonus and env.max_lift > 0.05 and float(np.min(env.pad_forces())) > 0.05:
            lift_bonus = True                        # partial credit (+0.3) is settled at the end
        if env.release_t is not None and env.data.time - env.release_t > 1.0:
            break
    res = env.evaluate()
    fail = reclassify(res, None, False)
    term = (1.0 if fail == "" else 0.3 if fail in ("dropped", "off_plate", "place_bad") and res.get("lifted") else
            -0.5 if fail == "pushed" else 0.0) - 0.1 * float(res.get("perm_set_mm") or 0.0)
    if RW:
        RW[-1] += term
    info = dict(seed=seed, speed=speed, fail=fail or "OK", success=int(fail == ""),
                perm_set_mm=float(res.get("perm_set_mm") or 0.0), peak_force_N=float(res.get("peak_force_N") or 0.0),
                ret=float(sum(RW)), n_dec=len(RW), sim_s=round(env.data.time, 2))
    return (np.array(X, np.float32), np.array(U, np.float32), np.array(LP, np.float32), np.array(V, np.float32),
            np.array(RW, np.float32)), info


def gae(r, v, gamma, lam):
    adv, last = np.zeros_like(r), 0.0
    for t in range(len(r) - 1, -1, -1):
        nv = v[t + 1] if t + 1 < len(r) else 0.0          # episodes end (terminal) at the last decision
        delta = r[t] + gamma * nv - v[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", help="D checkpoint (pretrained_model folder)")
    ap.add_argument("--mat", default="results_balls/press_fit_notear.json")
    ap.add_argument("--timestep", type=float, default=1 / 9600)
    ap.add_argument("--device", default="cpu",
                    help="where each worker runs D; a comma list (cuda:0,cuda:1) spreads the workers over GPUs")
    ap.add_argument("--egl-devices", default="",
                    help="comma list of MUJOCO_EGL_DEVICE_ID, one per --device entry (empty: keep the env's)")
    ap.add_argument("--threads", type=int, default=2, help="torch threads per worker")
    ap.add_argument("--crush-set", type=float, default=3.0,
                    help="mm, env 夾散 rule (only the squashed colour in the images; the reward ignores it)")
    ap.add_argument("--n-action-steps", type=int, default=8)
    ap.add_argument("--ddim-steps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--eps", type=int, default=None, help="episodes per iteration (default 2 x workers)")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.05, 0.1, 0.15])
    ap.add_argument("--vel-err", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--log-std", type=float, default=-1.0)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    # a running launcher fixes --workers when it starts; outputs/rl_max_workers (one number), when
    # present, caps it, so the worker count can still be lowered before RL begins (memory: ~2.6 GB each)
    cap = Path("outputs/rl_max_workers")
    if cap.exists():
        args.workers = min(args.workers, int(cap.read_text().split()[0]))
        print(f"workers capped to {args.workers} by {cap}", flush=True)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    eps = args.eps or 2 * args.workers
    torch.manual_seed(args.seed)
    # ProcessPoolExecutor, not mp.Pool: when a worker is killed (the server7 container OOM-killed 3 of
    # 24 on 2026-12-09) mp.Pool waits forever for its task; the executor raises BrokenProcessPool
    ctx = mp.get_context("spawn")
    pool = ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_winit, initargs=(
        args.policy, args.mat, args.timestep, args.device, args.n_action_steps, args.ddim_steps, args.threads,
        args.egl_devices, ctx.Value("i", 0), args.crush_set / 1000))
    n_in = pool.submit(_n_in_worker).result()      # FragileObs state + D action (9) + force estimate
    net = R.Residual(n_in, args.hid, args.log_std)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    seed_next, it0 = 2_000_000 + 100_000 * args.seed, 0
    if (out / "residual.pt").exists():             # resume after a crash / container restart
        ck = torch.load(out / "residual.pt", weights_only=False)
        net.load_state_dict(ck["state_dict"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        it0 = ck["it"] + 1
        seed_next = ck.get("seed_next", seed_next + it0 * eps)
        print(f"resumed from {out / 'residual.pt'} at iteration {it0}", flush=True)
    log_f = open(out / "log.csv", "a", newline="", encoding="utf-8")
    log_w = None
    t0 = time.time()
    try:
        for it in range(it0, args.iters):
            weights = dict(n_in=n_in, hid=args.hid, state_dict={k: v.clone() for k, v in net.state_dict().items()})
            jobs = [(seed_next + i, args.speeds[(seed_next + i) % len(args.speeds)], weights, False, args.vel_err)
                    for i in range(eps)]
            seed_next += eps
            outs = list(pool.map(_episode, jobs))
            infos = [o[1] for o in outs]
            trajs = [o[0] for o in outs if len(o[0][0])]
            X = np.concatenate([t[0] for t in trajs]); U = np.concatenate([t[1] for t in trajs])
            LP = np.concatenate([t[2] for t in trajs])
            ADV, RET = [], []
            for t in trajs:
                a_, r_ = gae(t[4], t[3], args.gamma, args.lam)
                ADV.append(a_); RET.append(r_)
            ADV, RET = np.concatenate(ADV), np.concatenate(RET)
            # input normalisation: running blend, frozen during the update (old log-probs stay valid
            # only if the normalisation used to compute them is unchanged, so update it AFTER)
            Xt, Ut = torch.from_numpy(X), torch.from_numpy(U)
            LPt, At, Rt = torch.from_numpy(LP), torch.from_numpy(ADV), torch.from_numpy(RET)
            At = (At - At.mean()) / (At.std() + 1e-8)
            n = len(Xt); kl_sum = clipfrac = 0.0; nb = 0
            for _ in range(args.epochs):
                perm = torch.randperm(n)
                for s in range(0, n, args.minibatch):
                    idx = perm[s:s + args.minibatch]
                    d, v = net.dist(Xt[idx])
                    lp = d.log_prob(Ut[idx]).sum(-1)
                    ratio = (lp - LPt[idx]).exp()
                    pg = -torch.min(ratio * At[idx], ratio.clamp(1 - args.clip, 1 + args.clip) * At[idx]).mean()
                    vl = 0.5 * ((v - Rt[idx]) ** 2).mean()
                    loss = pg + 0.5 * vl - 0.001 * d.entropy().sum(-1).mean()
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
                    with torch.no_grad():
                        kl_sum += float((LPt[idx] - lp).mean()); clipfrac += float(((ratio - 1).abs() > args.clip).float().mean())
                    nb += 1
            with torch.no_grad():
                m, sd = torch.from_numpy(X.mean(0)), torch.from_numpy(X.std(0) + 1e-3)
                if it == 0:
                    net.mu_x.copy_(m); net.sd_x.copy_(sd)
                else:
                    net.mu_x.mul_(0.9).add_(0.1 * m); net.sd_x.mul_(0.9).add_(0.1 * sd)
            row = dict(it=it, episodes=len(infos), success=np.mean([i["success"] for i in infos]),
                       perm_set_mm=np.median([i["perm_set_mm"] for i in infos]),
                       ret=np.mean([i["ret"] for i in infos]), decisions=n,
                       std=float(net.log_std.detach().exp().mean()), kl=kl_sum / max(nb, 1), clipfrac=clipfrac / max(nb, 1),
                       fails=";".join(f"{k}:{sum(i['fail'] == k for i in infos)}" for k in sorted({i["fail"] for i in infos})),
                       wall_s=round(time.time() - t0))
            if log_w is None:
                log_w = csv.DictWriter(log_f, fieldnames=list(row))
                if log_f.tell() == 0:
                    log_w.writeheader()
            log_w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}); log_f.flush()
            print(f"it {it}: success {row['success']:.2f} set {row['perm_set_mm']:.2f}mm ret {row['ret']:.3f} "
                  f"std {row['std']:.3f} kl {row['kl']:.4f} [{row['fails']}] ({row['wall_s']}s)", flush=True)
            ck = dict(n_in=n_in, hid=args.hid, state_dict=net.state_dict(), args=vars(args), it=it,
                      opt=opt.state_dict(), seed_next=seed_next)
            torch.save(ck, out / "residual.pt.tmp")     # atomic: a kill mid-save leaves the old file
            os.replace(out / "residual.pt.tmp", out / "residual.pt")
            if (it + 1) % args.save_every == 0:
                torch.save(ck, out / f"residual_it{it + 1:03d}.pt")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        log_f.close()


def _n_in_worker():
    from gen_demos_fragile import state_names
    return len(state_names()) + 9 + 1


if __name__ == "__main__":
    main()

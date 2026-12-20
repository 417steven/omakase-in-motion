"""Play a joint trajectory through the command layer on the sim, a dry run, or the real Cello.

Sources (pick one):
  --csv FILE        gripper-panel episode (action_* columns, real degrees)
  --npy FILE        N x 7 array in sim units (Motor_0..5 deg, gripper 0..100), 30 Hz
  --pose NAME       hold poses/NAME.json (real degrees) for --hold seconds
  --sim7 "a,b,..."  hold one sim command

Backends:
  --backend sim     omakase MuJoCo arm (default; nothing physical moves)
  --backend dry     opens the real Cello port, reads, computes targets, sends NOTHING
  --backend real    moves the Cello. First a slow approach to the first frame, then it asks
                    for Enter before playing.

Examples (sim venv, which has mujoco + pyserial):
  $py run_trajectory.py --csv ..\\hardware-checks\\demos\\episode_20261212_163034.csv
  $py run_trajectory.py --pose pose2 --backend dry
  $py run_trajectory.py --csv ...episode.csv --backend real --time-scale 2
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mapping  # noqa: E402
from cello_io import Monitor, RealCello, SimCello  # noqa: E402
from command_layer import CommandLayer, Limits, WorkspaceGuard  # noqa: E402
from runner import FPS, NAMES, Runner, Stop  # noqa: E402


def load_source(args, m) -> np.ndarray:
    """Trajectory as N x 7 sim commands at 30 Hz."""
    if args.csv:
        with open(args.csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        t = np.array([float(r["timestamp_s"]) for r in rows])
        real = np.array([[float(r[f"action_{n}"]) for n in NAMES] for r in rows])
        grid = np.arange(t[0], t[-1], 1.0 / FPS)
        real = np.stack([np.interp(grid, t, real[:, i]) for i in range(7)], 1)
        traj = np.array([mapping.real_to_sim(list(r), m) for r in real])
    elif args.npy:
        traj = np.load(args.npy).astype(float)
    elif args.pose:
        real = json.loads((HERE / "poses" / f"{args.pose}.json").read_text(encoding="utf-8"))["angle_deg"]
        traj = np.tile(mapping.real_to_sim(real, m), (int(args.hold * FPS), 1))
    elif args.sim7:
        traj = np.tile([float(v) for v in args.sim7.split(",")], (int(args.hold * FPS), 1))
    else:
        raise SystemExit("give one of --csv --npy --pose --sim7")
    if args.time_scale != 1.0:          # >1 = slower
        n = len(traj)
        src = np.arange(n)
        dst = np.linspace(0, n - 1, int(round(n * args.time_scale)))
        traj = np.stack([np.interp(dst, src, traj[:, i]) for i in range(7)], 1)
    return traj


def make_sim_backend(start_real7, m):
    sys.path.insert(0, str((HERE.parent if (HERE.parent / "omakase").is_dir() else HERE.parent / "omakase-in-motion")))
    from omakase.env import EpisodeCfg, SushiEnv
    env = SushiEnv(render=False)
    env.reset(EpisodeCfg(max_steps=10 ** 9))
    sim = mapping.real_to_sim(list(start_real7), m)
    env.data.qpos[env.arm_qadr] = np.deg2rad(sim[:6])
    env.data.ctrl[:6] = np.deg2rad(sim[:6])
    import mujoco
    mujoco.mj_forward(env.model, env.data)
    return SimCello(env, m)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv"); ap.add_argument("--npy"); ap.add_argument("--pose"); ap.add_argument("--sim7")
    ap.add_argument("--hold", type=float, default=3.0, help="seconds to hold --pose / --sim7")
    ap.add_argument("--backend", choices=("sim", "dry", "real"), default="sim")
    ap.add_argument("--port", help="Cello port; default: the panel's last identified follower")
    ap.add_argument("--time-scale", type=float, default=1.0, help=">1 plays slower")
    ap.add_argument("--arm-speed", type=float, default=90.0, help="slew limit deg/s, arm joints")
    ap.add_argument("--grip-speed", type=float, default=150.0, help="slew limit deg/s, gripper")
    ap.add_argument("--approach-speed", type=float, default=20.0, help="deg/s for the move to frame 0")
    ap.add_argument("--motion-time-ms", type=int, default=50, help="servo move duration per target")
    ap.add_argument("--no-guard", action="store_true", help="disable the FK workspace guard")
    ap.add_argument("--yes", action="store_true", help="real: do not wait for Enter after the approach")
    args = ap.parse_args()

    m = mapping.load()
    traj = load_source(args, m)
    print(f"trajectory: {len(traj)} frames, {len(traj) / FPS:.1f} s")

    if args.backend == "sim":
        from bounded_base_follow import FOLLOWER_CAL, calibration
        cal = calibration(FOLLOWER_CAL)
        if args.csv:   # the episode's own first measured pose
            with open(args.csv, newline="", encoding="utf-8") as f:
                r0 = next(csv.DictReader(f))
            start = [float(r0[f"obs_{n}"]) for n in NAMES]
        else:          # the real arm's folded reset pose
            reset = json.loads((HERE.parent / "hardware-checks" / "reset_pose.json").read_text(encoding="utf-8"))
            start = [reset["follower_deg"][n] for n in NAMES]
        backend = make_sim_backend(start, m)
    else:
        backend = RealCello(args.port, motion_time_ms=args.motion_time_ms, dry_run=args.backend == "dry")
        cal = backend.calibration
        print(f"Cello on {backend.port}, start pose {np.round(backend.start_pose, 1).tolist()}")

    limits = Limits.build(cal, m, arm_speed=args.arm_speed, grip_speed=args.grip_speed)
    start_real = backend.read()[0]
    limits = limits.including(start_real)
    print("bounds (real deg):", [tuple(round(v, 1) for v in b) for b in limits.bounds])
    guard = None if args.no_guard else WorkspaceGuard()
    layer = CommandLayer(m, limits, guard)
    # dry run: the arm does not move, so lag against the target is expected
    monitor = Monitor(limits.bounds, track_limit_deg=1e9 if args.backend == "dry" else 20.0)
    runner = Runner(backend, layer, monitor, realtime=args.backend != "sim",
                    log_name=f"traj_{args.backend}")
    try:
        runner.start()
        runner.move_to(list(traj[0]), speed_deg_s=args.approach_speed)
        print("at frame 0:", np.round(backend.read()[0], 1).tolist())
        if args.backend == "real" and not args.yes:
            input("press Enter to play the trajectory (Ctrl+C to abort) ")
        frames = iter(traj)
        runner.run(lambda obs, t: next(frames, None), max_s=len(traj) / FPS + 5)
        print("done.", runner.summary())
    except Stop as e:
        print("STOPPED:", e)
        print(runner.summary())
    except KeyboardInterrupt:
        print("aborted by user; the servos hold the last target")
    finally:
        backend.close()
        path = runner.save()
        if path:
            print("log:", path)


if __name__ == "__main__":
    main()

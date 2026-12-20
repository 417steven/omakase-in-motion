"""Step 7d: policy D (r3_082, diffusion) on the real Cello.

Settings from steps 7b/7c:
  * asynchronous chunked execution: a background thread runs one inference at a time (~0.24 s) on
    the newest 2 observations and publishes a 63-step chunk tagged with the step of its newest
    observation k0; at step k the main loop executes chunk[k - k0], so the inference latency is
    skipped over automatically; the next inference starts at least `--every` steps after the last;
  * the tracking base of D's relative actions (sushi + v * TAU) is led by an extra `--lead` s
    (0.2 s = measured arm lag; 7c: 20/20 in FragileSushiEnv with the lag emulated);
  * front tracker -> arm frame with belt_to_arm (real_scene.json); sushi centre z = belt + 12 mm;
  * state: pad compression 0 (no pad sensing), sushi width constant `--width-mm`;
  * absolute ("free", flag >= 0.5) targets are shifted by the sushi height difference sim - real
    (sim: on a plate, centre 63 mm; real: on the belt, centre 54 mm);
  * safety: hand target speed limit, TCP floor `--z-floor-mm` above the belt (the workspace guard
    stops the run at 14 mm), gripper command capped at `--grip-max`, IK error check.

D runs from the moment the sushi is seen upstream until the sushi is lifted (TCP above the sushi
centre + `--lift-mm` with the gripper closed); then the scripted ending of the baseline takes over:
hold, set the sushi back on the belt, open, retreat, home.

    D:\\Pendulum-data\\RPL\\Scripts\\python.exe d_real.py --backend sim --n 10 --lead 0   # code check in sim
    D:\\Pendulum-data\\RPL\\Scripts\\python.exe d_real.py --backend dry                   # cameras + D, arm still
    D:\\Pendulum-data\\RPL\\Scripts\\python.exe d_real.py --backend real --episodes 10 --record-raw
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OMAKASE = (HERE.parent if (HERE.parent / "omakase").is_dir() else HERE.parent / "omakase-in-motion")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(OMAKASE))
sys.path.insert(0, str(OMAKASE / "scripts"))
import mapping  # noqa: E402
from rule_c_real import FPS, RawCamera, Track, TrackerThread, belt_to_arm, write_csv  # noqa: E402

TAU = 0.12                       # omakase.tracker.TAU
SIM_SUSHI_MID_Z = 0.063          # FragileSushiEnv: sushi centre on its plate
DEFAULT_POLICY = r"D:\Pendulum-data\models\r3_082\diffusion_r3_082_D_s0"


# ------------------------------------------------------------------------------- chunk sources
def _obs_entry(pre, batch):
    """one observation as DiffusionPolicy.generate_actions wants it (normalized, images stacked)"""
    import torch
    b = pre(dict(batch))
    b = {k: v for k, v in b.items() if isinstance(v, torch.Tensor) and k.startswith("observation.")}
    keys = sorted(k for k in b if k.startswith("observation.images."))
    return {"observation.state": b["observation.state"],
            "observation.images": torch.stack([b[k] for k in keys], dim=-4)}


class AsyncChunks:
    """real time: inference in a background thread"""

    def __init__(self, policy, pre, post, n_obs, every):
        self.policy, self.pre, self.post, self.n_obs, self.every = policy, pre, post, n_obs, every
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.gen = 0
        self.active = False
        self.reset()
        self.running = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def reset(self):
        with self.lock:
            self.gen += 1                       # drops a result still being computed
            self.active = False
            self.obs = deque(maxlen=self.n_obs)
            self.k_obs = -1
            self.chunk, self.chunk_k, self.last_start = None, None, None
            self.n_inf, self.t_inf = 0, []

    def _loop(self):
        import torch
        while self.running:
            self.wake.wait(0.05)
            self.wake.clear()
            with self.lock:
                if not self.active or not self.obs or \
                        (self.last_start is not None and self.k_obs - self.last_start < self.every):
                    continue
                obs, k0, gen = list(self.obs), self.k_obs, self.gen
                self.last_start = k0
            tic = time.perf_counter()
            with torch.inference_mode():
                # normalization and the move to the GPU happen here, not in the control loop:
                # a CUDA copy in the main thread would wait for the running inference (7d dry run 1:
                # 250 ms stalls)
                obs = [_obs_entry(self.pre, raw) for raw in obs]
                b = {key: torch.stack([o[key] for o in obs], dim=1) for key in obs[0]}
                a = self.post(self.policy.diffusion.generate_actions(b)[0]).float().cpu().numpy()
            dt = time.perf_counter() - tic
            with self.lock:
                if gen == self.gen:
                    self.chunk, self.chunk_k = a, k0
                    self.n_inf += 1
                    self.t_inf.append(dt)

    def step(self, batch, k):
        """batch: this step's raw observation on the CPU"""
        o = batch
        with self.lock:
            if not self.obs:
                for _ in range(self.n_obs):
                    self.obs.append(o)
            else:
                self.obs.append(o)
            self.k_obs = k
            chunk, ck = self.chunk, self.chunk_k
        self.wake.set()
        if chunk is None:
            return None, -1
        i = min(k - ck, len(chunk) - 1)
        return chunk[i], i

    def close(self):
        self.running = False
        self.th.join(timeout=2.0)


class SimChunks:
    """sim (not real time): the same schedule with an emulated latency of `latency` steps"""

    def __init__(self, policy, pre, post, n_obs, every, latency):
        from sim_async_eval import ChunkRunner
        self.r = ChunkRunner(policy, pre, post, n_obs, latency, every)
        self.active = False
        self.reset()

    def reset(self):
        self.r.reset()
        self.active = False

    @property
    def n_inf(self):
        return self.r.n_inf

    @property
    def t_inf(self):
        return self.r.t_inf

    def step(self, batch, k):
        a = self.r.step(batch)
        return (None, -1) if a is None else (a, self.r.k - 1 - self.r.chunk_k)

    def close(self):
        pass


# ------------------------------------------------------------------------------- controller
class DReal:
    """phases: wait -> policy -> (hold -> lower -> release -> retreat -> done) | abort"""

    def __init__(self, ik, grasp_R, home_q, sushi_mid_z, belt_z, lead, free_dz, z_floor, max_v=0.35,
                 max_dyaw=0.10, grip_max=70.0, lift_dz=0.04, grip_closed=35.0, near_x=0.30,
                 trigger_y=-0.30, trigger_y_max=-0.10, y_give_up=0.15, policy_max_s=15.0, hold_s=0.8,
                 grasp_h=0.015, lift_latch=True, preclose_cap=None, open_above=0.008, yaw_lock=True,
                 x_offset=0.0, contact_g=None, grip_lift_s=1.0, low_y_offset=0.0,
                 yaw_guard=0.0):
        self.ik, self.grasp_R, self.home_q = ik, grasp_R, np.asarray(home_q, float)
        self.mid_z, self.belt_z, self.lead, self.free_dz, self.z_floor = sushi_mid_z, belt_z, lead, free_dz, z_floor
        self.max_v, self.max_dyaw, self.grip_max = max_v, max_dyaw, grip_max
        self.lift_dz, self.grip_closed = lift_dz, grip_closed
        self.near_x, self.trigger_y, self.trigger_y_max = near_x, trigger_y, trigger_y_max
        self.y_give_up, self.policy_max_s, self.hold_s, self.grasp_h = y_give_up, policy_max_s, hold_s, grasp_h
        self.home_pos = ik.fk(self.home_q)[0]
        self.lift_latch = lift_latch
        self.preclose_cap, self.open_above = preclose_cap, open_above
        self.yaw_lock, self.x_offset = yaw_lock, x_offset
        self.low_y_offset = low_y_offset
        self.yaw_guard = yaw_guard        # rad; 0 = off
        self.ik_err_max = 0.005
        self.contact_g, self.grip_lift_s = contact_g, grip_lift_s   # contact_g None: no grip lock

    def reset(self, q_now_rad):
        self.phase, self.t, self.t_phase = "wait", 0.0, 0.0
        self.q_cmd = np.array(q_now_rad, float)
        self.hand = self.ik.fk(self.q_cmd)[0]
        self.yaw = -math.pi / 4
        self.grip = 0.0
        self.seen_t = None
        self.lift_n = 0
        self.lifting, self.lift_xy = False, None
        self.yaw_hold = None
        self.grip_t, self.grip_v, self.grip_z = None, np.zeros(2), None
        self.last_v = np.zeros(2)
        self.yaw_ref = None               # sushi yaw seen while the hand is high (not occluded)
        self.k = 0                        # policy steps
        self.events = {}

    def _goto(self, ph):
        self.events[ph] = round(self.t, 3)
        self.phase, self.t_phase = ph, 0.0

    @property
    def policy_on(self):
        return self.phase == "policy"

    @property
    def finished(self):
        return self.phase in ("done", "abort") and self.t_phase > 0.8

    def _move(self, target, speed):
        d = np.asarray(target, float) - self.hand
        n = np.linalg.norm(d)
        step = speed / FPS
        self.hand = self.hand + (d if n <= step else d / n * step)

    def target_of(self, a, track):
        """D's 9-dim action -> TCP target, as DecomposedController with the lead and the real heights"""
        free = a[8] >= 0.5 or track.p is None
        if not free:
            base = np.array([track.p[0], track.p[1], self.mid_z])
            base[:2] += track.v * (TAU + self.lead)
            return base + a[0:3], free
        t = np.array(a[3:6], float)
        t[2] += self.free_dz
        return t, free

    def act(self, track, tcp_meas, grip_meas, a=None):
        """one step; a = D's action for this step (policy phase) or None. Returns (sim cmd, info)"""
        self.t += 1 / FPS
        self.t_phase += 1 / FPS
        info = {}
        p = track.p
        if self.phase == "wait":
            self._move(self.home_pos, 0.15)
            if p is not None and abs(p[0] - self.near_x) < 0.03 and self.trigger_y < p[1] < self.trigger_y_max:
                self.seen_t = self.t if self.seen_t is None else self.seen_t
                if self.t - self.seen_t > 0.2:
                    self._goto("policy")
            else:
                self.seen_t = None
        elif self.phase == "policy":
            self.k += 1
            if p is not None and track.v is not None:
                self.last_v = np.asarray(track.v, float)[:2]
            if p is not None and tcp_meas[2] > self.mid_z + 0.05:
                self.yaw_ref = float(track.yaw)
            lifted = tcp_meas[2] > self.mid_z + (0.02 if self.lifting else self.lift_dz) and grip_meas > self.grip_closed
            self.lift_n = self.lift_n + 1 if lifted and self.t_phase > 1.0 else 0
            if self.lift_n >= 5:
                self.events["lift_tcp_z_mm"] = round(1000 * tcp_meas[2], 1)
                self._goto("hold")
            elif p is not None and p[1] > self.y_give_up and not self.lifting and self.grip_t is None:
                self.events["gave_up_y_mm"] = round(1000 * p[1])
                self._goto("abort")
            elif self.t_phase > self.policy_max_s:
                self.events["policy_timeout"] = True
                self._goto("abort")
            elif a is not None:
                target, free = self.target_of(a, track)
                target[0] += self.x_offset
                target[2] = max(target[2], self.z_floor)
                low = tcp_meas[2] <= self.z_floor + self.open_above
                if self.yaw_lock and low and self.yaw_hold is None:
                    # 7d v3 session: D kept turning the wrist by 10-37 deg while the fingers closed and
                    # twisted the sushi; hold the yaw from the moment the hand is down
                    self.yaw_hold = self.yaw
                    self.events["yaw_hold_deg"] = round(math.degrees(self.yaw), 1)
                if self.contact_g is not None and self.grip_t is None and low and grip_meas >= self.contact_g:
                    # 7d v4 session: after the fingers touched the sponge, D's chunks still switched
                    # between free and tracking, each switch moved the hand 10-20 mm sideways at belt
                    # height and dragged the sushi. From contact on, the hand only rides with the belt.
                    self.grip_t, self.grip_v, self.grip_z = self.t, self.last_v.copy(), self.hand[2]
                    self.events["grip_lock"] = round(self.t, 3)
                gripped = self.grip_t is not None
                if low and not gripped and not free:
                    # 7d v5 session: at contact the TCP was 5-7 mm ahead of the sushi along the belt
                    # (6/6 episodes), one finger reached the sponge first and turned it 10-28 deg.
                    # Shift the aim back once the hand is down (not during the descent: lead 0.13
                    # there put the fingers on top of the sushi)
                    target[1] += self.low_y_offset
                forced = gripped and not self.lifting and self.t - self.grip_t > self.grip_lift_s
                if self.lift_latch and not self.lifting and ((free and grip_meas > self.grip_closed + 10
                                                              and target[2] > self.hand[2] + 0.005) or forced):
                    self.lifting = True                  # closed and D asks to go up: commit to the lift
                    self.events["lift_latch"] = round(self.t, 3)
                    if forced:
                        self.events["lift_forced"] = True
                    if gripped:
                        self.lift_xy = self.hand[:2].copy()
                if gripped and self.events.get("lift_forced"):
                    target[2] = max(target[2], self.mid_z + self.lift_dz + 0.015)
                if self.lifting:
                    # 7d session 1: the chunks alternated between tracking (stay at the belt) and free
                    # (go up) after the close, the hand bobbed at the belt and the sushi was pulled out
                    # in 4/10. Once committed: keep the last free xy for tracking-mode chunks, never go
                    # down, never loosen the grip.
                    if free:
                        self.lift_xy = target[:2].copy()
                    elif self.lift_xy is not None:
                        target[:2] = self.lift_xy
                    target[2] = max(target[2], self.hand[2])
                if gripped and (not self.lifting or self.hand[2] < self.grip_z + 0.012):
                    # sushi still on the belt: xy moves with the belt only, z never goes down
                    target[:2] = self.hand[:2] + self.grip_v / FPS
                    target[2] = max(target[2], self.hand[2])
                    if self.lifting:
                        self.lift_xy = target[:2].copy()
                info = {"free": int(free), "target_x": target[0], "target_y": target[1], "target_z": target[2]}
                self._move(target, self.max_v)
                if self.yaw_hold is None:
                    yaw_t = float(a[6])
                    if self.yaw_guard > 0 and self.yaw_ref is not None:
                        # 7d v6 session: D's yaw matched the sushi within 6 deg when the sushi yaw was
                        # inside the training range (sin 2yaw >= -0.5, i.e. -15..105 deg), and was 37-70
                        # deg off for sushi at -22 / -32 deg. Fall back to the perpendicular closing yaw
                        # (the equivalent nearest to D's) when D is that far off.
                        rule = self.yaw_ref + math.pi / 2
                        rule = yaw_t + math.remainder(rule - yaw_t, math.pi)
                        if abs(rule - yaw_t) > self.yaw_guard:
                            yaw_t = rule
                            self.events.setdefault("yaw_guard_t", round(self.t, 3))
                    self.yaw += float(np.clip(math.remainder(yaw_t - self.yaw, 2 * math.pi), -self.max_dyaw, self.max_dyaw))
                g = float(np.clip(a[7], 0.0, self.grip_max))
                if self.preclose_cap is not None and not self.lifting and \
                        tcp_meas[2] > self.z_floor + self.open_above:
                    # 7d session v2: D starts closing on the way down (gap ~31 mm on arrival over a
                    # 25 mm sponge), the fingers land on the sushi edges and push it. Like the teacher:
                    # stay at the pre-close opening until the TCP is down at grasp height
                    g = min(g, self.preclose_cap)
                if gripped:
                    # 7d v5: D kept closing slowly to grip_max (17.5 mm on a 25 mm sponge, 1.5 s);
                    # after contact go straight to the cap, like the baseline's position grasp
                    g = self.grip_max
                self.grip = max(g, self.grip) if (self.lifting or gripped) else g
        elif self.phase == "hold":
            if self.t_phase >= self.hold_s:
                self._goto("lower")
        elif self.phase == "lower":
            target = np.array([self.hand[0], self.hand[1], self.belt_z + self.grasp_h + 0.005])
            self._move(target, 0.08)
            if np.linalg.norm(self.hand - target) < 0.002:
                self._goto("release")
        elif self.phase == "release":
            self.grip = max(0.0, self.grip - 120 / FPS)
            if self.t_phase > 0.5:
                self._goto("retreat")
        elif self.phase == "retreat":
            up = self.hand.copy()
            up[2] = self.belt_z + 0.11
            self._move(up, 0.15)
            if self.t_phase > 0.8:
                self._goto("done")
        elif self.phase in ("done", "abort"):
            if self.phase == "abort":
                self.grip = max(0.0, self.grip - 120 / FPS)
                up = self.hand.copy()
                up[2] = max(up[2], self.belt_z + 0.075)
                self._move(up if self.t_phase < 0.5 else self.home_pos, 0.15)
            else:
                self._move(self.home_pos, 0.25)
        q_new, err = self.ik.solve(self.q_cmd, self.hand, self.grasp_R(self.yaw), iters=15)
        if err > self.ik_err_max and self.phase not in ("abort", "done"):
            self.events["ik_error_mm"] = round(1000 * float(err), 1)
            self.hand = self.ik.fk(self.q_cmd)[0]
            self._goto("abort")
        else:
            self.q_cmd = q_new
        cmd = list(np.rad2deg(self.q_cmd)) + [self.grip]
        info.update({"t": round(self.t, 4), "phase": self.phase, "hand_x": self.hand[0], "hand_y": self.hand[1],
                     "hand_z": self.hand[2], "hand_yaw_deg": math.degrees(self.yaw), "grip_cmd": self.grip,
                     "sushi_x": np.nan if p is None else p[0], "sushi_y": np.nan if p is None else p[1],
                     "sushi_vx": float(track.v[0]), "sushi_vy": float(track.v[1]),
                     "sushi_yaw_deg": math.degrees(track.yaw), "sushi_seen": int(p is not None),
                     "tcp_x": tcp_meas[0], "tcp_y": tcp_meas[1], "tcp_z": tcp_meas[2], "grip_meas": grip_meas})
        return cmd, info


def state_range(policy_dir):
    """min / max of observation.state in D's training set (MIN_MAX normalization)"""
    from safetensors.torch import load_file
    n = load_file(str(Path(policy_dir) / "policy_preprocessor_step_3_normalizer_processor.safetensors"))
    return n["observation.state.min"].numpy(), n["observation.state.max"].numpy()


class StateBuilder:
    """observation.state (30) as FragileObs.state builds it, from real measurements.

    Joint 3 (forearm roll) is set to 0 and every entry is clipped to the training range: D's
    training set has joint 3 within +-0.03 deg, so a real reading of 0.1 deg normalizes to ~4
    (range -1..1) and kept D in its waiting mode for the whole pass (7d dry run 1)."""

    def __init__(self, width_mm, mid_z, lo=None, hi=None):
        self.width_mm, self.mid_z, self.lo, self.hi = width_mm, mid_z, lo, hi

    def reset(self, gap_mm):
        self.h_open = deque([gap_mm] * 5, maxlen=5)
        self.h_pad = deque([0.0] * 5, maxlen=5)
        self.h_width = deque([self.width_mm] * 5, maxlen=5)

    def __call__(self, q_meas_sim, track, tcp, gap_mm):
        if track.p is not None:
            p = np.array([track.p[0], track.p[1], self.mid_z])
            feats = [*(p - tcp), *track.v, math.cos(2 * track.yaw), math.sin(2 * track.yaw), 1.0]
        else:
            feats = [0.0] * 8
        self.h_open.appendleft(gap_mm)
        self.h_pad.appendleft(0.0)
        self.h_width.appendleft(self.width_mm)
        st = np.concatenate([np.asarray(q_meas_sim, np.float32), np.asarray(feats, np.float32),
                             np.array([*self.h_open, *self.h_pad, *self.h_width], np.float32)])
        st[3] = 0.0
        if self.lo is not None:
            st = np.clip(st, self.lo, self.hi).astype(np.float32)
        return st


def make_batch(st, img_front_rgb, img_wrist_rgb, device):
    import torch
    from gen_demos_fragile import TASK
    b = {"observation.state": torch.from_numpy(st).float()[None].to(device), "task": [TASK]}
    for cam, img in (("front", img_front_rgb), ("wrist", img_wrist_rgb)):
        b[f"observation.images.{cam}"] = (torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)
                                          .float() / 255.0)[None].to(device)
    return b


def to_policy_image(cv2, frame_bgr):
    return cv2.cvtColor(cv2.resize(frame_bgr, (320, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def action_row(a, i):
    return {"chunk_i": i, **({} if a is None else {f"a{j}": float(a[j]) for j in range(9)})}


# ------------------------------------------------------------------------------- real / dry
def run_real(args, policy, pre, post, cfg):
    import cv2
    from cello_io import Monitor, RealCello
    from command_layer import CommandLayer, Limits, WorkspaceGuard
    from runner import LOG_DIR, Runner, Stop
    from omakase.env import SushiEnv
    from omakase.expert import IK, grasp_R
    from rule_c_real import RuleC

    m = mapping.load()
    sc = json.loads((HERE / "real_scene.json").read_text())
    belt_z = sc["belt_height_m"]
    mid_z = belt_z + args.sushi_h_mm / 2000
    ik = IK(SushiEnv(render=False, cameras=()))
    home_q = RuleC(ik, grasp_R, sushi_bottom_z=belt_z, near_x=sc["belt_centerline_x_m"]).home_q()
    ctl = DReal(ik, grasp_R, home_q, mid_z, belt_z, args.lead, free_dz=mid_z - SIM_SUSHI_MID_Z,
                z_floor=belt_z + args.z_floor_mm / 1000, max_v=args.max_v,
                grip_max=args.grip_max if args.grip_mm <= 0 else (52.3 - args.grip_mm) / 0.5,
                grip_lift_s=args.grip_lift_s, low_y_offset=args.low_y_offset_mm / 1000,
                yaw_guard=math.radians(args.yaw_guard_deg),
                near_x=sc["belt_centerline_x_m"], hold_s=args.hold_s, policy_max_s=args.policy_max_s,
                lift_dz=args.lift_mm / 1000, lift_latch=not args.no_lift_latch,
                preclose_cap=None if args.preclose_mm <= 0 else (52.3 - args.preclose_mm) / 0.5,
                yaw_lock=not args.no_yaw_hold, x_offset=args.x_offset_mm / 1000,
                contact_g=None if args.no_grip_lock else (52.3 - args.width_mm) / 0.5 - 2)
    sb = StateBuilder(args.width_mm, mid_z, *state_range(args.policy))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    raw = None
    if args.record_raw:
        raw = Path(args.raw_root) / f"d_{stamp}"
        (raw / "front").mkdir(parents=True, exist_ok=True)
        (raw / "wrist").mkdir(parents=True, exist_ok=True)
        print("raw recording:", raw)
    cam = TrackerThread(args.camera, args.cam_latency_s, raw_dir=None if raw is None else raw / "front")
    wrist = RawCamera(args.wrist_camera, None if raw is None else raw / "wrist")
    to_arm = belt_to_arm(sc)
    chunks = AsyncChunks(policy, pre, post, cfg.n_obs_steps, args.every)
    backend = RealCello(args.port, dry_run=args.backend == "dry")
    limits = Limits.build(backend.calibration, m).including(backend.start_pose)
    layer = CommandLayer(m, limits, WorkspaceGuard())
    monitor = Monitor(limits.bounds, track_limit_deg=1e9 if args.backend == "dry" else 20.0)
    run = Runner(backend, layer, monitor, realtime=True, log_name=f"d_{args.backend}")
    home = list(np.rad2deg(home_q)) + [0.0]
    name = f"d_{args.backend}_{stamp}"

    def ask(text):
        if args.backend == "real" and not args.yes:
            input(text + " (Enter; Ctrl+C aborts) ")

    def frames():
        f, w = cam.last_frame, wrist.last_frame
        return (None if f is None else f[0]), (None if w is None else w[0])

    # warm-up: the first CUDA inference is slow
    t0 = time.time()
    while frames()[0] is None or frames()[1] is None:
        if time.time() - t0 > 10:
            raise SystemExit("no frames from the cameras")
        time.sleep(0.1)
    all_logs, results = [], []
    try:
        real = run.start()
        print("home (sim deg):", np.round(home, 1).tolist())
        ask("move to the home pose")
        for ep in range(1, args.episodes + 1):
            run.move_to(home, speed_deg_s=args.speed)
            for _ in range(int(0.5 * FPS)):
                real = run.step(home, "settle")
            ctl.reset(np.deg2rad(mapping.real_to_sim(backend.read()[0], m)[:6]))
            chunks.reset()
            print(f"\n=== episode {ep}/{args.episodes}")
            ask("armed: put a sushi on the running belt (upstream end)")
            print("waiting for a sushi (Ctrl+C to stop) ...")
            t_end = time.monotonic() + args.max_s
            last_phase, log = None, []
            real = backend.read()[0]
            while time.monotonic() < t_end and not ctl.finished:
                meas = mapping.real_to_sim(real, m)
                tcp = ik.fk(np.deg2rad(meas[:6]))[0]
                gap_mm = max(0.0, (real[6] - 1.4) * 0.641)
                snap = to_arm(cam.snapshot())
                t_obs = time.monotonic()
                a, i = None, -1
                if ctl.phase == "policy" or (ctl.phase == "wait" and ctl.seen_t is not None):
                    if not chunks.active:
                        chunks.active = True
                        sb.reset(gap_mm)
                    fr, wr = frames()
                    st = sb(meas, snap, tcp, gap_mm)
                    a, i = chunks.step(make_batch(st, to_policy_image(cv2, fr), to_policy_image(cv2, wr),
                                                  "cpu"), ctl.k)
                elif chunks.active:
                    chunks.active = False
                cmd, row = ctl.act(snap, tcp, meas[6], a if ctl.phase == "policy" else None)
                row.update(action_row(a, i))
                row["mono"] = round(t_obs, 4)
                row["n_inf"] = chunks.n_inf
                for j in range(7):
                    row[f"q_meas_{j}"] = meas[j]
                    row[f"q_cmd_{j}"] = cmd[j]
                row["gap_meas_mm"] = gap_mm
                log.append(row)
                real = run.step(cmd, ctl.phase)
                if ctl.phase != last_phase:
                    print(f"t {ctl.t:5.2f}  {ctl.phase:8s} sushi ({1000 * row['sushi_x']:.0f}, "
                          f"{1000 * row['sushi_y']:.0f}) hand ({1000 * ctl.hand[0]:.0f}, {1000 * ctl.hand[1]:.0f}, "
                          f"{1000 * ctl.hand[2]:.0f}) grip {ctl.grip:.0f}  inferences {chunks.n_inf}")
                    last_phase = ctl.phase
            chunks.active = False
            ti = chunks.t_inf
            print("events:", ctl.events, f" inference {1000 * np.mean(ti):.0f} ms x {len(ti)}" if ti else "")
            all_logs += [dict(r, episode=ep) for r in log]
            run.move_to(home, speed_deg_s=args.speed)
            verdict = ""
            if args.backend == "real":
                verdict = input("result? y = lifted and put back, n = missed, d = dropped, p = pushed, "
                                "other text = note: ").strip()
            results.append({"episode": ep, "result": verdict, "end_phase": ctl.phase,
                            "events": json.dumps(ctl.events),
                            "infer_ms": round(1000 * float(np.mean(ti)), 1) if ti else ""})
            write_csv(LOG_DIR / f"{name}_results.csv", results)
            write_csv(LOG_DIR / f"{name}_ctl.csv", all_logs)
    except Stop as e:
        print("STOPPED:", e)
    except KeyboardInterrupt:
        print("aborted by user; the servos hold the last target")
    finally:
        chunks.close()
        cam.close()
        wrist.close()
        print("log:", run.save())
        write_csv(LOG_DIR / f"{name}_ctl.csv", all_logs)
        if raw is not None:
            write_csv(raw / "front" / "frames.csv", cam.raw_frames)
            write_csv(raw / "wrist" / "frames.csv", wrist.frames)
            write_csv(raw / "ctl.csv", all_logs)
            if results:
                write_csv(raw / "results.csv", results)
        backend.close()
        if results:
            ok = sum(r["result"].lower() == "y" for r in results)
            print(f"\nresults: {ok}/{len(results)} lifted   ({LOG_DIR / f'{name}_results.csv'})")
            for r in results:
                print(f"  ep {r['episode']:2d}  {r['result'] or '-':6s} end {r['end_phase']}")


# ------------------------------------------------------------------------------- sim check
def run_sim(args, policy, pre, post, cfg):
    """the same controller, state builder and chunk schedule in FragileSushiEnv, through
    CommandLayer + SimCello; success = sushi lifted 3 cm and put back without a drop"""
    from bounded_base_follow import FOLLOWER_CAL, calibration
    from cello_io import Monitor, SimCello
    from command_layer import CommandLayer, Limits, WorkspaceGuard
    from runner import Runner, Stop
    from omakase.expert import IK, grasp_R
    from omakase.fragile import FragileParams, FragileSushiEnv, NoisyTracker
    from omakase.grasp import GraspController, Teacher
    from eval_fragile import episode_cfg

    cal, m = calibration(FOLLOWER_CAL), mapping.load()
    env = FragileSushiEnv(pad="spring", render=True, cameras=("front", "wrist"))
    env.home_q = GraspController(env, Teacher()).home_q()
    ik = IK(env)
    tc = env.scene.track
    chunks = SimChunks(policy, pre, post, cfg.n_obs_steps, args.every, args.latency)
    out = HERE / "logs" / "d_sim"
    out.mkdir(parents=True, exist_ok=True)
    rows, steps, ok = [], [], 0
    rng_state = state_range(args.policy)
    for n in range(args.n):
        seed = args.seed + n
        ecfg = episode_cfg(seed, args.belt_speed)
        fp = FragileParams.sample(np.random.default_rng(seed + 11), t=0.5, vel_err=0.05)
        obs = env.reset(ecfg, fp)
        mid_z = float(env.sushi_center()[2])
        bottom = mid_z - 0.010
        ctl = DReal(ik, grasp_R, env.home_q, mid_z, bottom, args.lead, free_dz=0.0, z_floor=bottom + 0.008,
                    max_v=args.max_v, grip_max=args.grip_max, near_x=tc.near_x, trigger_y=-0.40,
                    hold_s=args.hold_s, policy_max_s=args.policy_max_s, lift_dz=args.lift_mm / 1000,
                    grasp_h=0.012, lift_latch=not args.no_lift_latch,
                    yaw_lock=not args.no_yaw_hold,
                    contact_g=None if args.no_grip_lock else (53.2 - 1000 * fp.width) / 0.5 - 2)
        sb = StateBuilder(1000 * (fp.width + fp.width_err), mid_z, *rng_state)
        r = np.random.default_rng(seed + 23)
        tracker = NoisyTracker(env)
        tracker.reset(np.random.default_rng(r.integers(1 << 31)))
        backend = SimCello(env, m)
        limits = Limits.build(cal, m).including(backend.read()[0])
        run = Runner(backend, CommandLayer(m, limits, WorkspaceGuard()), Monitor(limits.bounds), realtime=False)
        info, lifted_max, held = "", 0.0, None
        try:
            run.start()
            ctl.reset(env.data.qpos[env.arm_qadr].copy())
            chunks.reset()
            policy.reset()
            for _ in range(ecfg.max_steps):
                p = tracker.update()
                trk = Track(p, tracker.v, tracker.yaw) if p is not None else Track()
                tcp = env.data.site_xpos[env.tcp].copy()
                js = env.joint_state()
                gap_mm = 1000 * env.pos_to_gap(float(js[6]))
                a, i = None, -1
                if ctl.phase == "policy" or (ctl.phase == "wait" and ctl.seen_t is not None):
                    if not chunks.active:
                        chunks.active = True
                        sb.reset(gap_mm)
                    st = sb(js, trk, tcp, gap_mm)
                    o = backend.last_obs if backend.last_obs is not None else obs
                    a, i = chunks.step(make_batch(st, o["front"], o["wrist"], args.device), ctl.k)
                cmd, row = ctl.act(trk, tcp, float(js[6]), a if ctl.phase == "policy" else None)
                steps.append(dict(row, **action_row(a, i), seed=seed, sim_t=round(env.data.time, 4),
                                  sushi_z=float(env.sushi_center()[2])))
                run.step(cmd, ctl.phase)
                lifted_max = max(lifted_max, env.max_lift)
                if ctl.phase == "lower" and held is None:      # end of the hold: still in the fingers?
                    held = bool(env.sushi_center()[2] > mid_z + 0.02)
                if ctl.finished:
                    break
        except Stop as e:
            info = f"STOP {e}"
        success = bool(held)
        ok += success
        ti = chunks.t_inf
        rows.append({"seed": seed, "success": int(success), "held": held, "lift_mm": round(1000 * lifted_max, 1),
                     "end_phase": ctl.phase, "events": json.dumps(ctl.events), "info": info,
                     "n_inference": chunks.n_inf, "infer_ms": round(1000 * float(np.mean(ti)), 1) if ti else ""})
        print(f"seed {seed}: {'OK ' if success else 'FAIL'} lift {1000 * lifted_max:5.1f} mm  end {ctl.phase:8s} "
              f"events {ctl.events} {info}", flush=True)
    name = f"d_sim_L{args.latency}_E{args.every}_lead{args.lead}_v{args.belt_speed}"
    write_csv(out / f"{name}.csv", rows)
    write_csv(out / f"{name}_steps.csv", steps)
    print(f"lifted and put back {ok}/{args.n}  ({out / (name + '.csv')})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("sim", "dry", "real"), default="dry")
    ap.add_argument("--policy", default=DEFAULT_POLICY)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ddim-steps", type=int, default=10)
    ap.add_argument("--every", type=int, default=8, help="new inference at least this many steps after the last")
    ap.add_argument("--lead", type=float, default=0.2,
                    help="extra tracking lead, s (0.2: 5/5 lifted; 0.13 = measured TCP lag: fingers landed on the sushi)")
    ap.add_argument("--no-yaw-hold", action="store_true", help="let D turn the wrist while closing")
    ap.add_argument("--x-offset-mm", type=float, default=6.0,
                    help="real: added to the TCP target x (the arm settles 5-7 mm short toward the base; "
                         "v3 session: sushi 2-7 mm beyond the TCP when the fingers close across the belt)")
    ap.add_argument("--preclose-mm", type=float, default=39.0,
                    help="real: gripper opening kept until the TCP is at grasp height (width + 14 mm, as the "
                         "teacher); 0 = off")
    ap.add_argument("--no-grip-lock", action="store_true",
                    help="let D move the hand sideways after the fingers touch the sushi")
    ap.add_argument("--no-lift-latch", action="store_true", help="let D go back down after it starts the lift")
    ap.add_argument("--max-v", type=float, default=0.35, help="hand target speed limit, m/s")
    ap.add_argument("--grip-mm", type=float, default=22.0,
                    help="real: smallest finger gap (baseline position grasp: 23 mm); <=0 uses --grip-max")
    ap.add_argument("--yaw-guard-deg", type=float, default=20.0,
                    help="real: use the perpendicular closing yaw when D's yaw is further off than this (0 = off)")
    ap.add_argument("--low-y-offset-mm", type=float, default=-9.0,
                    help="real: along-belt aim shift once the hand is at grasp height, before contact")
    ap.add_argument("--grip-lift-s", type=float, default=0.6,
                    help="real: force the lift this long after the fingers touch the sushi")
    ap.add_argument("--grip-max", type=float, default=70.0, help="gripper command cap (sim 0-100; 70 = 17 mm)")
    ap.add_argument("--z-floor-mm", type=float, default=15.0, help="real: lowest TCP target above the belt")
    ap.add_argument("--lift-mm", type=float, default=30.0, help="TCP this far above the sushi centre = lifted")
    ap.add_argument("--policy-max-s", type=float, default=15.0)
    ap.add_argument("--hold-s", type=float, default=0.8)
    ap.add_argument("--width-mm", type=float, default=25.0, help="sushi width fed to D (constant)")
    ap.add_argument("--sushi-h-mm", type=float, default=24.0, help="real sushi height (centre = belt + h/2)")
    # real / dry
    ap.add_argument("--port", default=None)
    ap.add_argument("--camera", type=int, default=2)
    ap.add_argument("--wrist-camera", type=int, default=1)
    ap.add_argument("--cam-latency-s", type=float, default=0.06)
    ap.add_argument("--record-raw", action="store_true")
    ap.add_argument("--raw-root", default=r"D:\Pendulum-data\real_rec")
    ap.add_argument("--speed", type=float, default=20.0, help="deg/s for the move to home")
    ap.add_argument("--max-s", type=float, default=60.0, help="per episode")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--yes", action="store_true")
    # sim check
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=50_000)
    ap.add_argument("--belt-speed", type=float, default=0.08)
    ap.add_argument("--latency", type=int, default=8, help="sim: emulated inference latency, steps")
    args = ap.parse_args()

    from eval_policy import load_policy
    policy, pre, post, cfg = load_policy(args.policy, args.device, None, 63, args.ddim_steps)
    (run_sim if args.backend == "sim" else run_real)(args, policy, pre, post, cfg)


if __name__ == "__main__":
    main()

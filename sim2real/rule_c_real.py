"""Rule C (group C of omakase-in-motion) for the real Cello, driven by the front-camera tracker.

Same phases and numbers as omakase.grasp.GraspController: wait -> approach -> align (start gate)
-> descend -> close -> settle -> lift -> (place | put back) -> release -> retreat. Differences:
  * tracking comes from the front camera (front_tracker.FrontTracker in a background thread),
    extrapolated to "now" with the tracked velocity plus the camera latency;
  * there is no force sensor: the stop comes from a pluggable contact test. On the real arm it is
    the gripper lag (measured angle stuck behind the target = fingers blocked by the sushi),
    then a small squeeze past the contact angle;
  * the scene heights come from real_scene.json (sushi straight on the belt, no plate);
  * default ending: lift, hold, set the sushi back on the belt and let go (no plate needed);
    --place x y z (mm) moves it to a spot instead.

    ..\\cello-sushi-sim\\.venv\\Scripts\\python.exe rule_c_real.py --backend dry     # tracker + plan, arm still
    ..\\cello-sushi-sim\\.venv\\Scripts\\python.exe rule_c_real.py --backend real
Validation in sim (same controller, sim tracker and pad force as the contact test):
    ..\\cello-sushi-sim\\.venv\\Scripts\\python.exe rule_c_real.py --backend sim --n 10
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str((HERE.parent if (HERE.parent / "omakase").is_dir() else HERE.parent / "omakase-in-motion")))
sys.path.insert(0, str((HERE.parent if (HERE.parent / "omakase").is_dir() else HERE.parent / "omakase-in-motion") / "scripts"))
sys.path.insert(0, str(HERE.parent / "hardware-checks"))
import mapping  # noqa: E402

FPS = 30
GAP0_MM = 52.3                 # real finger gap at sim gripper 0 (see mapping.json)


def real_gap_to_sim(gap_m):
    return float(np.clip((GAP0_MM - 1000 * gap_m) / 2 / 25.0 * 100.0, 0.0, 100.0))


def belt_to_arm(sc):
    """belt-referenced world (ruler, front camera, tracker) -> arm kinematics frame, from tcp_check.py:
    arm = R(rot) (belt + shift); identity if real_scene.json has no 'belt_to_arm' entry"""
    cfg = sc.get("belt_to_arm")
    if not cfg:
        return lambda tr: tr
    a = math.radians(cfg["rot_deg"])
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    shift = np.array(cfg["shift_mm"][:2]) / 1000

    def f(tr):
        if tr.p is None:
            return tr
        p = tr.p.copy()
        p[:2] = R @ (p[:2] + shift)
        return Track(p, R @ tr.v, tr.yaw + a)
    return f


class Track:
    """what the controller sees of the sushi at one instant"""
    def __init__(self, p=None, v=(0.0, 0.0), yaw=0.0):
        self.p = None if p is None else np.asarray(p, float)
        self.v = np.asarray(v, float)
        self.yaw = float(yaw)


class RuleC:
    HOVER = 0.075          # above the sushi bottom while approaching
    LIFT = 0.11
    PREGRASP_UP = 0.026    # align height above the grasp height

    def __init__(self, ik, grasp_R, sushi_bottom_z, near_x, grasp_h=0.015, width_cam=0.025,
                 gap_open=0.050, gap_to_cmd=real_gap_to_sim, place=None, trigger_y=-0.25, tau_ff=0.04,
                 preclose_margin=0.014, slow_margin=0.002, fast_v=0.02, close_v=0.010, gap_min=0.008,
                 gate_err=0.002, gate_s=0.3, gate_timeout_s=2.0, settle_s=0.15, hand_speed=0.25,
                 hold_s=2.0, lag_s=0.0, grip_gap=None, lock_track=False, servo_corr=False):
        self.ik, self.grasp_R = ik, grasp_R
        self.z0, self.near_x, self.grasp_h = sushi_bottom_z, near_x, grasp_h
        self.width_cam, self.gap_open, self.gap_to_cmd = width_cam, gap_open, gap_to_cmd
        self.place = None if place is None else np.asarray(place, float)
        self.trigger_y, self.tau_ff = trigger_y, tau_ff
        self.preclose_margin, self.slow_margin = preclose_margin, slow_margin
        self.fast_v, self.close_v, self.gap_min = fast_v, close_v, gap_min
        self.gate_err, self.gate_n, self.gate_timeout = gate_err, int(round(gate_s * FPS)), gate_timeout_s
        self.settle_s, self.hand_speed, self.hold_s = settle_s, hand_speed, hold_s
        self.lag_s = lag_s            # arm follows its target this late: lead the target by it
        self.grip_gap = grip_gap      # position grasp: stop closing here even without contact
        self.lock_track = lock_track  # from descend on, ignore the camera (fingers corrupt the blob)
        self.servo_corr = servo_corr  # remove the TCP error measured during align from the grasp target
        self.belt_dir = np.array([0.0, 1.0])   # belt direction in the controller frame (set by run_real)
        self.home_pos = np.array([near_x - 0.03, -0.03, sushi_bottom_z + 0.10])
        self.log = []
        self.on_release = None
        self.trigger_y_max = -0.10   # a sushi already past this when first seen is left alone
        self.y_give_up = 0.15        # abort the grasp if the sushi gets this far downstream
        self.ik_err_max = 0.005

    def home_q(self):
        q, err = self.ik.solve(np.deg2rad([0, 7, 23, 0, 60, 40]), self.home_pos, self.grasp_R(-math.pi / 4),
                               iters=300)
        assert err < 1e-3, err
        return q

    def home_cmd(self):
        return list(np.rad2deg(self.home_q())) + [self.gap_to_cmd(self.gap_open)]

    def reset(self, q_now_rad):
        self.phase, self.t_phase = "wait", 0.0
        self.q_cmd = np.array(q_now_rad, float)
        self.hand = self.ik.fk(self.q_cmd)[0]
        self.hand_yaw = -math.pi / 4
        self.gap_cmd = self.gap_open
        self.gate_count = 0
        self.seen_t = None
        self.contact_gap = None
        self.last_track = None
        self.lock = None
        self.err_ema = None
        self.corr = np.zeros(2)
        self.events = {}
        self.t = 0.0
        self.log = []

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def close_yaw(sushi_yaw):
        c = math.remainder(sushi_yaw + math.pi / 2, 2 * math.pi)
        return min([c - 2 * math.pi, c - math.pi, c, c + math.pi, c + 2 * math.pi], key=lambda a: abs(a + math.pi / 4))

    def _move(self, target, speed, dt):
        d = target - self.hand
        n = np.linalg.norm(d)
        step = speed * dt
        self.hand = target.copy() if n <= step else self.hand + d / n * step

    def _aim(self, p, v):
        lead = self.tau_ff + self.lag_s
        return np.array([p[0] + v[0] * lead - self.corr[0], p[1] + v[1] * lead - self.corr[1], 0.0])

    def _goto(self, ph):
        self.events[ph] = round(self.t, 3)
        self.phase, self.t_phase = ph, 0.0

    @property
    def finished(self):
        return self.phase in ("done", "abort") and self.t_phase > 0.3

    # ---------------------------------------------------------------- main
    def act(self, track: Track, tcp_meas, contact: bool, contact_gap=None):
        """one control step: returns the sim command (6 joints deg + sim gripper)"""
        dt = 1.0 / FPS
        self.t += dt
        self.t_phase += dt
        p, v = track.p, track.v
        if self.lock is not None and self.phase in ("descend", "close", "settle"):
            # locked at the start of the descent: belt motion from the last clean estimate
            lp, lv, lyaw, lt = self.lock
            p = lp.copy()
            p[:2] += lv * (self.t - lt)
            v, track = lv, Track(p, lv, lyaw)
        elif p is not None:
            self.last_track = (p.copy(), v.copy(), track.yaw, self.t)
        elif self.phase in ("descend", "close", "settle") and self.last_track is not None:
            # the fingers hide the sushi while grasping: coast on the last estimate
            lp, lv, lyaw, lt = self.last_track
            p = lp.copy()
            p[:2] += lv * (self.t - lt)
            v, track = lv, Track(p, lv, lyaw)
        lost = p is None
        yaw_c = self.close_yaw(track.yaw)
        gz_grasp = self.z0 + self.grasp_h

        if self.phase in ("approach", "align", "descend", "close", "settle") and not lost and \
                p[1] > self.y_give_up:
            self.events["gave_up_y_mm"] = round(1000 * p[1])
            self._goto("abort")                     # too far downstream: out of reach soon
        if self.phase == "wait":
            self._move(self.home_pos, self.hand_speed, dt)
            if not lost and abs(p[0] - self.near_x) < 0.02 and self.trigger_y < p[1] < self.trigger_y_max:
                self.seen_t = self.seen_t if self.seen_t is not None else self.t
                if self.t - self.seen_t > 0.2:
                    self._goto("approach")
            else:
                self.seen_t = None
        elif self.phase in ("approach", "align", "descend", "close", "settle") and lost:
            self._goto("abort")                     # sushi gone before it was lifted
        elif self.phase == "approach":
            aim = self._aim(p, v)
            target = np.array([aim[0] + v[0] * 0.12, aim[1] + v[1] * 0.12, self.z0 + self.HOVER])
            self.hand_yaw += np.clip(math.remainder(yaw_c - self.hand_yaw, 2 * math.pi), -0.1, 0.1)
            self._move(target, self.hand_speed + np.linalg.norm(v), dt)
            self.gap_cmd = max(self.width_cam + self.preclose_margin, self.gap_cmd - 0.05 * dt)
            if np.linalg.norm(self.hand[:2] - target[:2]) < 0.004 and \
                    abs(math.remainder(yaw_c - self.hand_yaw, 2 * math.pi)) < 0.05:
                self._goto("align")
        elif self.phase == "align":
            gz = gz_grasp + self.PREGRASP_UP
            aim = self._aim(p, v)
            target = np.array([aim[0], aim[1], gz])
            self.hand_yaw += np.clip(math.remainder(yaw_c - self.hand_yaw, 2 * math.pi), -0.05, 0.05)
            self._move(target, 0.12 + np.linalg.norm(v), dt)
            self.gap_cmd = max(self.width_cam + self.preclose_margin, self.gap_cmd - 0.05 * dt)
            if abs(self.hand[2] - gz) < 0.002:
                ev = np.asarray(tcp_meas)[:2] - (target[:2] - v * (self.tau_ff + self.lag_s) + self.corr)
                self.err_ema = ev if self.err_ema is None else 0.85 * self.err_ema + 0.15 * ev
                err = np.linalg.norm(ev)
                self.gate_count = self.gate_count + 1 if err < self.gate_err else 0
                if self.gate_count >= self.gate_n or self.t_phase > self.gate_timeout:
                    self.events["gate_timeout"] = self.gate_count < self.gate_n
                    if self.servo_corr and self.err_ema is not None:
                        self.corr = np.clip(self.err_ema, -0.015, 0.015)
                        self.events["servo_corr_mm"] = [round(float(1000 * c), 1) for c in self.corr]
                    if self.lock_track:
                        # the belt only moves along its own direction: keep that component of the
                        # tracked velocity (the sideways part is tracker noise, worst for a sushi
                        # lying along the belt)
                        bd = self.belt_dir
                        self.lock = (p.copy(), bd * float(v @ bd), track.yaw, self.t)
                    self._goto("descend")
        elif self.phase == "descend":
            aim = self._aim(p, v)
            self._move(np.array([aim[0], aim[1], gz_grasp]), 0.12 + np.linalg.norm(v), dt)
            if abs(self.hand[2] - gz_grasp) < 0.001:
                self._goto("close")
        elif self.phase == "close":
            aim = self._aim(p, v)
            self._move(np.array([aim[0], aim[1], self.hand[2]]), 0.1 + np.linalg.norm(v), dt)
            if contact:
                self.contact_gap = self.gap_cmd if contact_gap is None else contact_gap
                self.events["contact_gap_mm"] = round(1000 * self.contact_gap, 2)
                self._goto("settle")
            elif self.gap_cmd > self.width_cam + self.slow_margin:            # fast part
                self.gap_cmd = max(self.width_cam + self.slow_margin, self.gap_cmd - self.fast_v * dt)
            else:
                floor = self.gap_min if self.grip_gap is None else max(self.gap_min, self.grip_gap)
                self.gap_cmd = max(floor, self.gap_cmd - self.close_v * dt)
                if self.grip_gap is not None and self.gap_cmd <= floor:
                    # position grasp: a soft sushi gives no measurable lag; hold at the grip gap
                    self.contact_gap = floor + self.squeeze_m
                    self.events["position_grip_mm"] = round(1000 * floor, 1)
                    self._goto("settle")
                elif self.gap_cmd <= self.gap_min:
                    self.events["no_contact"] = True
                    self._goto("settle")
        elif self.phase == "settle":
            aim = self._aim(p, v)
            self._move(np.array([aim[0], aim[1], self.hand[2]]), 0.1 + np.linalg.norm(v), dt)
            if self.t_phase >= self.settle_s:
                self.v_lift = np.array([v[0], v[1], 0.0])
                self._goto("lift")
        elif self.phase == "lift":
            decay = max(0.0, 1 - self.t_phase / 0.4)
            target = self.hand + self.v_lift * decay * dt
            target[2] = self.z0 + self.LIFT
            self._move(target, 0.15, dt)
            if self.hand[2] > self.z0 + self.LIFT - 0.003:
                self._goto("hold")
        elif self.phase == "hold":
            if self.t_phase >= (self.hold_s if self.place is None else 0.3):
                self._goto("transfer" if self.place is not None else "lower")
        elif self.phase == "transfer":
            target = np.array([self.place[0], self.place[1], self.z0 + self.LIFT])
            self._move(target, self.hand_speed, dt)
            if np.linalg.norm(self.hand - target) < 0.003:
                self._goto("lower")
        elif self.phase == "lower":
            # sushi bottom ~5 mm above the surface it goes onto
            if self.place is not None:
                target = np.array([self.place[0], self.place[1], self.place[2] + self.grasp_h + 0.005])
            else:
                target = np.array([self.hand[0], self.hand[1], gz_grasp + 0.005])
            self._move(target, 0.08, dt)
            if np.linalg.norm(self.hand - target) < 0.002:
                if self.on_release is not None:
                    self.on_release()           # sim scoring needs to know when the release starts
                self._goto("release")
        elif self.phase == "release":
            self.gap_cmd = min(self.gap_open, self.gap_cmd + 0.06 * dt)
            if self.t_phase > 0.5:
                self._goto("retreat")
        elif self.phase == "retreat":
            target = self.hand.copy()
            target[2] = self.z0 + self.LIFT
            self._move(target, 0.15, dt)
            if self.t_phase > 0.8:
                self._goto("done")
        elif self.phase in ("done", "abort"):
            if self.phase == "abort":
                self.gap_cmd = min(self.gap_open, self.gap_cmd + 0.06 * dt)
                up = self.hand.copy()
                up[2] = max(up[2], self.z0 + self.HOVER)
                self._move(up if self.t_phase < 0.5 else self.home_pos, 0.15, dt)
            else:
                self._move(self.home_pos, self.hand_speed, dt)

        q_new, err = self.ik.solve(self.q_cmd, self.hand, self.grasp_R(self.hand_yaw), iters=15)
        if err > self.ik_err_max and self.phase not in ("abort", "done"):
            # target out of reach: keep the last good joints and give up
            self.events["ik_error_mm"] = round(1000 * float(err), 1)
            self.hand = self.ik.fk(self.q_cmd)[0]
            self._goto("abort")
        else:
            self.q_cmd = q_new
        g = self.gap_cmd if self.contact_gap is None or self.phase not in ("settle", "lift", "hold", "transfer", "lower") \
            else self.squeeze_gap()
        self.log.append({"t": round(self.t, 4), "phase": self.phase,
                         "hand_x": self.hand[0], "hand_y": self.hand[1], "hand_z": self.hand[2],
                         "hand_yaw_deg": math.degrees(self.hand_yaw), "gap_cmd_mm": 1000 * g,
                         "sushi_x": np.nan if lost else p[0], "sushi_y": np.nan if lost else p[1],
                         "sushi_vy": v[1], "sushi_yaw_deg": math.degrees(track.yaw),
                         "tcp_x": tcp_meas[0], "tcp_y": tcp_meas[1], "tcp_z": tcp_meas[2], "contact": int(contact)})
        return list(np.rad2deg(self.q_cmd)) + [self.gap_to_cmd(g)]

    squeeze_m = 0.0013     # hold this much tighter than the contact opening (real: ~2 deg of servo)

    def squeeze_gap(self):
        return max(self.gap_min, self.contact_gap - self.squeeze_m)


# ------------------------------------------------------------------------------- real camera
class TrackerThread:
    """front camera + FrontTracker in the background; snapshot() extrapolates to now"""

    def __init__(self, camera=2, latency_s=0.06, record_dir=None, raw_dir=None):
        import cv2
        import front_tracker as F
        self.cv2, self.trk, self.latency = cv2, F.make_tracker(), latency_s
        self.cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self.cap.isOpened():
            raise SystemExit(f"camera {camera} not available")
        self.lock = threading.Lock()
        self.state = (None, np.zeros(2), 0.0, None)
        self.record_dir, self.frames = record_dir, []
        self.raw_dir, self.raw_frames = raw_dir, []      # every frame, no overlay (policy input)
        self.n = 0
        self.last_frame = None                           # (BGR frame, monotonic t) for a policy
        self.running = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                continue
            t = time.monotonic()
            p = self.trk.update(frame, t)
            with self.lock:
                self.state = (None if p is None else p.copy(), self.trk.v.copy(), self.trk.yaw, t)
                self.n += 1
                self.last_frame = (frame, t)
            if self.raw_dir is not None:
                name = f"f{self.n:05d}.jpg"
                self.cv2.imwrite(str(self.raw_dir / name), frame, [self.cv2.IMWRITE_JPEG_QUALITY, 92])
                self.raw_frames.append({"file": name, "t": f"{t:.4f}"})
            if self.record_dir is not None and self.n % 2 == 0:
                name = f"f{self.n:05d}.jpg"
                self.cv2.imwrite(str(self.record_dir / name), self.trk.draw(frame))
                self.frames.append({"file": name, "t": f"{t:.4f}"})

    def snapshot(self):
        with self.lock:
            p, v, yaw, t = self.state
        if p is None:
            return Track()
        dt = time.monotonic() - t + self.latency
        q = p.copy()
        q[:2] += v * dt
        return Track(q, v, yaw)

    def close(self):
        self.running = False
        self.th.join(timeout=1.0)
        self.cap.release()


class RawCamera:
    """second camera (wrist) saved frame by frame with monotonic timestamps (out_dir None: not saved;
    the newest frame is always in last_frame)"""

    def __init__(self, camera, out_dir=None):
        import cv2
        self.cv2, self.out_dir, self.frames, self.n = cv2, out_dir, [], 0
        self.last_frame = None
        for _ in range(5):                      # DirectShow can refuse while another camera opens
            time.sleep(0.5)
            self.cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
            if self.cap.isOpened():
                break
            self.cap.release()
        else:
            raise SystemExit(f"camera {camera} not available")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.running = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                continue
            t = time.monotonic()
            self.n += 1
            self.last_frame = (frame, t)
            if self.out_dir is None:
                continue
            name = f"w{self.n:05d}.jpg"
            self.cv2.imwrite(str(self.out_dir / name), frame, [self.cv2.IMWRITE_JPEG_QUALITY, 92])
            self.frames.append({"file": name, "t": f"{t:.4f}"})

    def close(self):
        self.running = False
        self.th.join(timeout=1.0)
        self.cap.release()


class GripperContact:
    """fingers blocked: measured gripper angle stays behind the closing target"""

    def __init__(self, block_deg=3.0, frames=2):
        self.block, self.need, self.n = block_deg, frames, 0

    def __call__(self, real_meas_deg, real_target_deg):
        lag = real_meas_deg - real_target_deg            # closing = angle decreasing
        self.n = self.n + 1 if lag > self.block else 0
        return self.n >= self.need, lag


def write_csv(path, rows):
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


# ------------------------------------------------------------------------------- real / dry run
def run_real(args):
    from cello_io import Monitor, RealCello
    from command_layer import CommandLayer, Limits, WorkspaceGuard
    from runner import LOG_DIR, Runner, Stop
    from omakase.env import SushiEnv
    from omakase.expert import IK, grasp_R

    m = mapping.load()
    sc = json.loads((HERE / "real_scene.json").read_text())
    ik = IK(SushiEnv(render=False, cameras=()))
    place = None if args.place is None else [v / 1000 for v in args.place]
    ctl = RuleC(ik, grasp_R, sushi_bottom_z=sc["belt_height_m"], near_x=sc["belt_centerline_x_m"],
                grasp_h=args.grasp_h_mm / 1000, width_cam=args.width_mm / 1000, gap_open=args.open_mm / 1000,
                place=place, close_v=args.close_mm_s / 1000, gate_timeout_s=args.gate_timeout_s,
                tau_ff=args.tau_ff, lag_s=args.lag_s, gate_err=args.gate_err_mm / 1000, gate_s=args.gate_s,
                hold_s=args.hold_s, lock_track=not args.no_lock, servo_corr=args.corr,
                grip_gap=None if args.grip_mm <= 0 else args.grip_mm / 1000)
    ctl.squeeze_m = args.squeeze_deg * 0.641 / 1000
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rec = None
    if args.record:
        rec = LOG_DIR / f"rule_c_{args.backend}_{stamp}_frames"
        rec.mkdir(parents=True, exist_ok=True)
    raw = wrist = None
    if args.record_raw:
        raw = Path(args.raw_root) / f"{stamp}"
        (raw / "front").mkdir(parents=True, exist_ok=True)
        (raw / "wrist").mkdir(parents=True, exist_ok=True)
        print("raw recording:", raw)
    cam = TrackerThread(args.camera, args.cam_latency_s, rec, raw_dir=None if raw is None else raw / "front")
    if raw is not None:
        wrist = RawCamera(args.wrist_camera, raw / "wrist")
    to_arm = belt_to_arm(sc)
    ctl.belt_dir = to_arm(Track(np.zeros(3), (0.0, 1.0), 0.0)).v
    backend = RealCello(args.port, dry_run=args.backend == "dry")
    limits = Limits.build(backend.calibration, m).including(backend.start_pose)
    layer = CommandLayer(m, limits, WorkspaceGuard())
    monitor = Monitor(limits.bounds, track_limit_deg=1e9 if args.backend == "dry" else 20.0)
    run = Runner(backend, layer, monitor, realtime=True, log_name=f"rule_c_{args.backend}")
    contact = GripperContact(args.block_deg)

    def ask(text):
        if args.backend == "real" and not args.yes:
            input(text + " (Enter; Ctrl+C aborts) ")

    all_logs, results = [], []
    try:
        run.start()
        home = ctl.home_cmd()
        print("home (sim deg):", np.round(home, 1).tolist())
        ask("move to the home pose")
        for ep in range(1, args.episodes + 1):
            run.move_to(home, speed_deg_s=args.speed)
            for _ in range(int(0.5 * FPS)):
                run.step(home, "settle")
            ctl.reset(np.deg2rad(mapping.real_to_sim(backend.read()[0], m)[:6]))
            print(f"\n=== episode {ep}/{args.episodes}")
            ask("armed: put a sushi on the running belt (upstream end)")
            print("waiting for a sushi (Ctrl+C to stop) ...")
            t_end = time.monotonic() + args.max_s
            last_phase = None
            real = backend.read()[0]
            while time.monotonic() < t_end and not ctl.finished:
                meas_sim = mapping.real_to_sim(real, m)
                tcp = ik.fk(np.deg2rad(meas_sim[:6]))[0]
                closing = ctl.phase == "close"
                hit, lag = contact(real[6], layer.last[6]) if closing and args.backend == "real" else (False, 0.0)
                gap_now = max(0.0, (real[6] - 1.4) * 0.641 / 1000)
                snap = to_arm(cam.snapshot())
                t_obs = time.monotonic()
                cmd = ctl.act(snap, tcp, hit, contact_gap=gap_now if hit else None)
                row = ctl.log[-1]
                row["mono"] = round(t_obs, 4)
                for j, v in enumerate(meas_sim):
                    row[f"q_meas_{j}"] = v                  # measured, sim convention (deg, gripper 0..100)
                for j, v in enumerate(cmd):
                    row[f"q_cmd_{j}"] = v
                row["gap_meas_mm"] = 1000 * gap_now
                row["sushi_vx"] = float(snap.v[0])
                row["sushi_seen"] = int(snap.p is not None)
                real = run.step(cmd, ctl.phase)
                if ctl.phase != last_phase:
                    tr = ctl.log[-1]
                    print(f"t {ctl.t:5.2f}  {ctl.phase:9s} sushi ({1000 * tr['sushi_x']:.0f}, {1000 * tr['sushi_y']:.0f}) "
                          f"hand ({1000 * ctl.hand[0]:.0f}, {1000 * ctl.hand[1]:.0f}, {1000 * ctl.hand[2]:.0f}) "
                          f"gap {tr['gap_cmd_mm']:.1f} mm  lag {lag:.1f} deg")
                    last_phase = ctl.phase
            print("events:", ctl.events)
            if not ctl.finished:
                print("time limit reached in phase", ctl.phase)
            all_logs += [dict(r, episode=ep) for r in ctl.log]
            run.move_to(home, speed_deg_s=args.speed)
            verdict = ""
            if args.backend == "real":
                verdict = input("result? y = lifted and put back, n = missed, d = dropped, "
                                "s = squeezed too hard, other text = note: ").strip()
            results.append({"episode": ep, "result": verdict, "end_phase": ctl.phase,
                            "events": json.dumps(ctl.events)})
            write_csv(LOG_DIR / f"rule_c_{args.backend}_{stamp}_results.csv", results)
    except Stop as e:
        print("STOPPED:", e)
    except KeyboardInterrupt:
        print("aborted by user; the servos hold the last target")
    finally:
        cam.close()
        print("log:", run.save())
        all_logs += [dict(r, episode=len(results) + 1) for r in ctl.log] if ctl.log and \
            (not all_logs or all_logs[-1]["t"] != ctl.log[-1]["t"]) else []
        write_csv(LOG_DIR / f"rule_c_{args.backend}_{stamp}_ctl.csv", all_logs)
        if rec is not None:
            write_csv(rec / "frames.csv", cam.frames)
        if raw is not None:
            if wrist is not None:
                wrist.close()
                write_csv(raw / "wrist" / "frames.csv", wrist.frames)
            write_csv(raw / "front" / "frames.csv", cam.raw_frames)
            write_csv(raw / "ctl.csv", all_logs)
            if results:
                write_csv(raw / "results.csv", results)
            print(f"raw recording: {raw} ({len(cam.raw_frames)} front, "
                  f"{0 if wrist is None else len(wrist.frames)} wrist frames)")
        backend.close()
        if results:
            ok = sum(r["result"].lower() == "y" for r in results)
            print(f"\nresults: {ok}/{len(results)} lifted   "
                  f"({LOG_DIR / f'rule_c_{args.backend}_{stamp}_results.csv'})")
            for r in results:
                print(f"  ep {r['episode']:2d}  {r['result'] or '-':6s} end {r['end_phase']}")


# ------------------------------------------------------------------------------- sim check
def run_sim(args):
    """same controller in the omakase fragile env: sim tracker, pad force as the contact test,
    through CommandLayer + SimCello like the real run"""
    from bounded_base_follow import FOLLOWER_CAL, calibration
    from cello_io import Monitor, SimCello
    from command_layer import CommandLayer, Limits, WorkspaceGuard
    from runner import Runner, Stop
    from omakase.expert import IK, grasp_R
    from omakase.fragile import FragileParams, FragileSushiEnv, NoisyTracker, PadSensor
    from eval_fragile import episode_cfg

    cal, m = calibration(FOLLOWER_CAL), mapping.load()
    env = FragileSushiEnv(pad="spring")
    ik = IK(env)
    tc = env.scene.track
    ok = 0
    for i in range(args.n):
        seed = args.seed + i
        cfg = episode_cfg(seed, args.belt_speed)
        fp = FragileParams.sample(np.random.default_rng(seed + 11), t=0.5, vel_err=0.05, k_pad_nominal=750.0)
        ctl = RuleC(ik, grasp_R, sushi_bottom_z=tc.height + 0.008, near_x=tc.near_x, grasp_h=0.012,
                    width_cam=fp.width + fp.width_err, gap_open=env.gap0 if hasattr(env, "gap0") else 0.05,
                    gap_to_cmd=lambda g: float(env.gap_to_pos(g)),
                    place=[*env.model.geom_pos[env.g_place][:2], 0.008],
                    close_v=args.close_mm_s / 1000, gap_min=0.003, tau_ff=args.tau_ff,
                    lock_track=args.sim_lock, servo_corr=args.sim_lock)
        ctl.squeeze_m = 0.0                   # like ForceRule: stop where the force rule fired
        ctl.on_release = env.mark_release
        if not getattr(env, "_home_done", False):
            env.home_q = ctl.home_q()
            env._home_done = True
        env.reset(cfg, fp)
        ctl.gap_open = env.gap0
        r = np.random.default_rng(seed + 23)
        tracker = NoisyTracker(env)
        tracker.reset(np.random.default_rng(r.integers(1 << 31)))
        pad = PadSensor(k_nominal=750.0)
        pad.reset(np.random.default_rng(r.integers(1 << 31)))
        backend = SimCello(env, m)
        limits = Limits.build(cal, m).including(backend.read()[0])
        layer = CommandLayer(m, limits, WorkspaceGuard())
        run = Runner(backend, layer, Monitor(limits.bounds), realtime=False)
        info = ""
        try:
            real = run.start()
            ctl.reset(env.data.qpos[env.arm_qadr].copy())
            for _ in range(cfg.max_steps):
                p = tracker.update()
                pad.update(float(env.pad_comp().mean()))
                trk = Track(p, tracker.v, tracker.yaw) if p is not None else Track()
                tcp = env.data.site_xpos[env.tcp].copy()
                cmd = ctl.act(trk, tcp, pad.force_est >= args.F)
                real = run.step(cmd, ctl.phase)
                if ctl.finished:
                    break
        except Stop as e:
            info = f"STOP {e}"
        res = env.evaluate()
        ok += bool(res["success"])
        print(f"seed {seed}: {'OK ' if res['success'] else 'FAIL'} {res['fail']:10s} phase {ctl.phase:8s} "
              f"events {ctl.events} {info}", flush=True)
    print(f"success {ok}/{args.n}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("sim", "dry", "real"), default="dry")
    ap.add_argument("--port", default=None)
    ap.add_argument("--camera", type=int, default=2)
    ap.add_argument("--cam-latency-s", type=float, default=0.06)
    ap.add_argument("--record", action="store_true", help="save tracker overlay frames")
    ap.add_argument("--record-raw", action="store_true",
                    help="save clean front + wrist frames and per-step state (policy test data)")
    ap.add_argument("--raw-root", default=r"D:\Pendulum-data\real_rec")
    ap.add_argument("--wrist-camera", type=int, default=1)
    ap.add_argument("--place", type=float, nargs=3, default=None, help="drop spot x y z (mm); default: back on the belt")
    ap.add_argument("--grasp-h-mm", type=float, default=15.0, help="TCP above the belt when closing")
    ap.add_argument("--width-mm", type=float, default=25.0, help="sushi width across the fingers")
    ap.add_argument("--open-mm", type=float, default=50.0)
    ap.add_argument("--close-mm-s", type=float, default=10.0)
    ap.add_argument("--block-deg", type=float, default=3.0, help="gripper lag that means contact")
    ap.add_argument("--squeeze-deg", type=float, default=2.0)
    ap.add_argument("--gate-timeout-s", type=float, default=1.0)
    ap.add_argument("--tau-ff", type=float, default=0.04)
    ap.add_argument("--lag-s", type=float, default=0.20, help="real: arm tracking lag to lead by (logs: 0.20 s)")
    ap.add_argument("--no-lock", action="store_true", help="real: keep following the camera while grasping")
    ap.add_argument("--sim-lock", action="store_true", help="sim: use the track lock and servo correction too")
    ap.add_argument("--corr", action="store_true",
                    help="real: subtract the TCP error seen during align (off: it pushed the hand off the sushi)")
    ap.add_argument("--gate-s", type=float, default=0.15, help="real: gate must hold this long")
    ap.add_argument("--hold-s", type=float, default=0.8, help="real: hold time in the air before putting back")
    ap.add_argument("--gate-err-mm", type=float, default=12.0,
                    help="real: start gate tolerance (servos settle 5-7 mm short of the target)")
    ap.add_argument("--grip-mm", type=float, default=23.0,
                    help="real: position grasp, close to this gap even without contact (0 = off)")
    ap.add_argument("--speed", type=float, default=20.0, help="deg/s for the move to home")
    ap.add_argument("--max-s", type=float, default=60.0, help="per episode")
    ap.add_argument("--episodes", type=int, default=1, help="real/dry: grasp attempts in one session")
    ap.add_argument("--yes", action="store_true")
    # sim check
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=50_000)
    ap.add_argument("--belt-speed", type=float, default=0.08)
    ap.add_argument("--F", type=float, default=1.0, help="sim: pad force that counts as contact")
    args = ap.parse_args()
    (run_sim if args.backend == "sim" else run_real)(args)


if __name__ == "__main__":
    main()

# Sim-to-real log: omakase-in-motion on the real StarAI Cello

Running record of the sim-to-real transfer, kept for the final report. The simulation is
Steven's omakase-in-motion (MuJoCo, repo `417steven/omakase-in-motion`). The robot is a
StarAI Cello follower arm with Fashion Star UART servos (1 Mbaud). Everything lives in
`final-project/sim2real/`; numbers are measured values unless marked otherwise.

Plan, in order: 0 servo faults, 1 joint mapping, 2 sim-to-real command layer, 3 unloaded
trajectory test, 4 cameras, 5 sensing (tracker), 6 rule C on the real arm, 7 learned policies D/E.

| Step | Status | Date |
|---|---|---|
| 0 Servo faults | done (by the user) | before 2026-12-12 |
| 1 Joint mapping | done | 2026-12-12 |
| 2 Command layer | done, verified in sim and on hardware | 2026-12-12 |
| 3 Unloaded trajectory test | done on hardware | 2026-12-12 |
| 4 Cameras | done: wrist (hand-eye) and front (fixed, matched to sim) | 2026-12-12 / 2026-12-19 |
| 5 Sensing | front-camera sushi tracker done; force sensing replaced by gripper lag | 2026-12-19 |
| 6 Scripted baseline (fixed opening) on the real arm | v4: 9/10 lifted on the moving belt (mixed orientations) | 2026-12-20 |
| 7 D/E policies | models load and run in sim on the laptop; real deployment not started | 2026-12-19 |

---

## Coordinate frames and the real scene

- World frame = sim world frame: origin at the Cello base centre on the base-bottom plane,
  +x toward the belt, +y to the arm's left, z up. The belt runs +y, the same as in sim.
- Real scene (`real_scene.json`), measured:

| Quantity | Real | Sim |
|---|---|---|
| Belt top above base bottom | 42 mm | 45 mm |
| Belt centreline x | 300 mm | 300 mm |
| Belt width | 100 mm | 100 mm |
| Belt length | 700 mm | 700 mm |
| Belt extent along y | -261.7 to +438.3 mm (not centred on the arm) | -350 to +350 mm |
| Belt speed | 76.5-83 mm/s measured by the tracker (nominal 100) | 50 / 100 / 150 mm/s |
| Sushi support | directly on the belt | plate 8 mm above the belt |
| Table below base bottom | 30 mm | - |

- Because the belt is not centred on the arm (the camera mount forced this), a sushi can start
  at most about 235 mm upstream of the arm instead of 300 mm in sim: about 0.65 s less lead time.
  The y = -261.7 mm reference is the end of the black belt frame (the green belt surface wraps
  down about 35 mm inside it; one measurement mix-up came from this).

## Step 1: joint mapping

- Joints 1-6: sim degrees = calibrated real degrees (identity, as the vendor ROS2 driver
  suggests); confirmed visually on two poses rendered in sim next to photos of the real arm.
  The joint 3 sign was only checked at small angles.
- Gripper (measured): 1.4 deg = 0 mm gap, 107.5 deg = 68.1 mm, linear 0.641 mm/deg.
  Sim gripper 0..100 maps to real 82.9..5.0 deg; the real gripper opens wider than the sim one
  (sim maximum gap 52.3 mm).
- Tools: `read_pose.py` (read-only), `render_pose.py`, `mapping.py` / `mapping.json`.

## Step 2: command layer (`command_layer.py`, `cello_io.py`, `runner.py`)

Every sim command (6 joint angles + sim gripper) passes through one layer before the servos:
1. clip the gripper to 0..100 and convert with the mapping;
2. clamp each joint to the calibrated real range minus 3 deg, intersected with the sim limits;
3. slew-limit (90 deg/s arm, 150 deg/s gripper);
4. workspace guard: forward kinematics of the target in the omakase MuJoCo model; the TCP must
   stay 14 mm above the belt (inside the belt band) or the table, and links 3-6 20 mm above the
   table. A violating target is replaced by the last safe one and the run stops.

A 30 Hz runner logs every tick (`logs/*.csv`). A monitor stops the run on servo faults, voltage
outside 10-13 V, joints lagging their targets by more than 20 deg, or stalls. Backends: real
arm, dry run (reads the arm, sends nothing), and a sim backend that steps MuJoCo with the
converted command.

- Check in sim (`verify_layer.py`): rule C run directly 29/30, rule C through the layer 29/30,
  so the layer does not change the behaviour.
- Mirror support (`mapping.mirrored()`, off by default): the Cello is exactly mirror-symmetric
  (negating joints 1, 4, 6 mirrors the TCP about the xz plane; 0.000 mm error over 200 random
  poses). Prepared for a mirrored scene, not needed in the end.

## Step 3: unloaded trajectory test (`run_trajectory.py`)

- Replayed a recorded teleoperation episode (1342 frames, 44.7 s) through the layer: in sim,
  then dry, then on the arm at half and full speed.
- Hardware: no faults, peak current 0.27 A, tracking lag RMS 0.5-2.5 deg (largest on Motor_4).
- Real control timing: loop median 31 ms, mean 35 ms, p95 47 ms. The arm joints follow their
  targets about 3-4 frames late (~120 ms), the gripper 2 frames late. Motor_4 sags a steady
  +1.7-1.9 deg under gravity.
- Effect in sim: rule C with a 4-frame actuation delay still succeeds 29/30. Raising the
  velocity feed-forward `tau_ff` from 0.04 to 0.17 s to compensate made it worse (10/30), so
  0.04 s is kept.

## Step 4a: wrist camera (hand-eye calibration)

- Intrinsics (ChArUco, `calibrate_intrinsics.py`): RMS 0.42 px, vertical FOV 59.3 deg.
- Hand-eye (eye-in-hand, ArUco marker on the belt, 25 captures, 5 excluded because the marker
  moved): RMS 10.9 px; camera in link6 at (2.6, -62.7, -33.2) mm.
- Accuracy test (`goto_marker.py`: detect the marker, move the gripper over it): x error about
  10 mm and z error about 11 mm against a ruler. The camera looks about 65 deg off the gripper
  axis, so small orientation errors become large position errors.
- A static grasp test with the wrist camera (`grasp_static.py`) missed the sushi (no contact
  down to an 8 mm gap). Decision: track the sushi with a fixed front camera, as in the sim.

## Step 4b: front camera (fixed, matched to the sim camera)

Sim front camera: position (80, -320, 420) mm, looking at (260, -60, 45) mm, vertical FOV 55 deg.

1. Rough alignment: live image blended with a sim render of the front view (`camera_align.py`).
2. Intrinsics: 41 ChArUco frames, RMS 0.43 px, vertical FOV 58.8 deg (sim 55; training
   randomized FOV by +-5 deg).
3. Extrinsics (`calibrate_front_extrinsics.py`): ChArUco board lying flat at a measured spot,
   PnP, board-to-world transform; checked by projecting the belt outline back into the image.
4. The first mount was 10 cm too low and 9.4 deg off (outside the training randomization of
   +-2-3 cm, +-3-5 deg). A live tool (`front_pose_live.py`) solved the camera pose every frame
   from the board and told the user how to move it.

| Final front camera | Real | Sim | Difference |
|---|---|---|---|
| Position (mm) | (77.7, -325.5, 422.8) | (80, -320, 420) | < 6 mm |
| Viewing direction | | | 0.6 deg |
| Optical axis on the belt (mm) | (259, -56) | (260, -60) | 4 mm |
| Vertical FOV | 58.8 deg | 55 deg | 3.8 deg |

## Step 5: front-camera sushi tracker (`front_tracker.py`)

Same outputs as the sim trackers: sushi centre p, belt-plane velocity v, long-axis yaw (modulo
pi), and whether it is seen; `features()` gives the 8 tracker features of the D/E state.

- Detection: yellow HSV mask (H 25-45, S >= 35, V >= 110) inside the image region of the belt.
  The wooden table is also yellowish (H 15-22), hence the hue floor and the region of interest.
  The black bands on the mock-up split it into pieces: pieces closer than 45 px are grouped and
  their convex hull filled.
- Position (no depth): every hull pixel is cast as a ray onto the horizontal plane at the
  sushi's mid height (belt + 12 mm). The top face dominates and lands beyond the true centre
  along the camera's viewing direction, so the centre is pulled back 8 mm along that direction.
  Calibrated on one ruler point: raw error 8.0 mm along the view, -1.5 mm across; 1.9 mm after
  correction.
- Yaw: second moments of the hull polygon on the plane (uniform in world area). The visible
  side faces smear the footprint along the view direction by s = H x distance / height; that
  smear (s^2/12 along the view direction) is subtracted before the principal-axis fit. Drift
  over the tracked range went from 10-14 deg to 3-5 deg (three runs: across, along, 45 deg).
- Tracking: constant-velocity least-squares fit over the last 30 accepted measurements (as in
  the sim). Candidates must lie on the belt and have a plausible size (projected area, which
  does not depend on the distance to the camera). While tracking, only blobs within 6 cm of the
  prediction are accepted. A blob shrinking below 60 % of its recent area counts as occluded by
  the gripper and is skipped. After 1 s without a measurement, or past y = +250 mm, the track is
  dropped.
- Results: static sushi steady to about 0.5 mm; moving sushi tracked every frame from
  y = -240 to +250 mm; belt speed 76.5-83 mm/s; camera thread runs at about 28 fps.
- Problems found on recordings and fixed: pale yellow below the first saturation threshold;
  table pixels merged into the blob; a distant sushi treated as occluded (pixel count shrinks
  with distance); a yellow plug off the belt end captured the track; prediction running away
  after the sushi left.

## Step 6: scripted grasp baseline on the real arm, fixed opening (`rule_c_real.py`)

Rule C (group C in the sim) closes the gripper at a fixed speed until a force threshold, without
any learned model. The real controller copies the phases and numbers of the sim
`GraspController`: wait -> approach -> align (start gate: TCP within 2 mm of the target for
0.3 s, 2 s timeout) -> descend -> close (fast to width + 2 mm, then 10 mm/s) -> settle 0.15 s ->
lift -> hold -> put back / place -> release -> retreat.

Changes for the real arm:
- tracking from the front camera in a background thread, extrapolated to "now" with the
  tracked velocity plus 60 ms camera latency;
- no force sensor: contact = the measured gripper angle lags the closing target by more than
  3 deg for 2 frames (fingers blocked), then hold 2 deg (~1.3 mm) tighter;
- while the fingers hide the sushi, the controller coasts on the last track;
- safety aborts: the sushi must be first seen upstream of y = -100 mm; give up (open, lift, go
  home) if it passes y = +150 mm before the lift or if the inverse kinematics misses by more
  than 5 mm; the workspace guard stays active;
- default ending sets the sushi back on the belt (no plate needed); `--place x y z` for a spot.

Results:
- Sim, same controller through the command layer and sim backend (sim tracker, pad force as the
  contact test, older fragile-sushi model at 0.5 N): 10/10 at 0.10 m/s and 10/10 at 0.08 m/s.
  The first runs scored 0/10 because the sim's release marker was not called (scoring only).
- Hardware dry run 1: triggered on a sushi already in front of the arm and chased it out of
  reach; the workspace guard stopped it. This led to the trigger window and the give-up rules.
- Hardware dry run 2: triggered at y = -192 mm, aligned at -166 mm, gate timeout (expected:
  the arm does not move in a dry run), closing from y = +9 mm, gave up at +150 mm (expected: no
  contact without motion). No slew limiting, clamping or guard events during the grasp phases;
  loop median 31 ms, p95 62 ms.
- Real runs 1-3 (2026-12-19): all three triggered, aligned and descended on the moving sushi, then
  closed down to an 18 mm commanded gap without contact and gave up at y = +150 mm. No faults,
  clamps or guard events.
- First reading of the recorded front frames suggested the fingers were several cm off the sushi.
  This was wrong (the tall finger bodies mislead in the oblique view); the ruler check below
  showed the static error is 10-17 mm.
- Absolute TCP check (`tcp_check.py`): gripper sent to 5 points over the belt (fingertips 20 mm
  above it), fingertip centre measured by ruler from belt features.

| Target (mm) | FK minus ruler (mm) |
|---|---|
| (300, 0) | (-2.3, -16.3, -3.4) |
| (300, -120) | (4.8, -11.5, -4.3) |
| (300, 120) | (-4.5, -10.5, -4.8) |
| (265, 0) | (-1.7, -14.4, -5.7) |
| (335, 0) | (0.7, -10.2, -3.4) |

- The pattern is a frame mismatch, not joint zero errors: a joint-offset fit (joints 1, 2, 3, 5)
  left up to 9.4 mm, while a rigid planar transform between the belt-referenced frame (ruler,
  front camera, tracker) and the arm frame fits to 2.3 mm rms: rotation 2.39 deg, shift
  (-0.8, -24.9) mm (`real_scene.json` `belt_to_arm`). The arm also sits ~4 mm higher than FK
  (left uncorrected; it only raises the pads).
- Arm tracking lag measured in the close phase of all three runs: 0.20 s (about 18 mm at
  90 mm/s). In the failed runs this lag and the frame offset nearly cancelled, so the fingers were
  close to the sushi, matching what the user saw ("reached the sushi").
- Why no grasp: the gripper closed from 39 to 19 mm with a constant 1.4 deg lag and constant
  current, i.e. no measurable resistance. The lag contact test cannot see a soft sushi (the
  position servo squeezes it without stalling). Confirmed by the user: the mock sushi is made of sponge and gives
  almost no resistance, so neither gripper lag nor servo current can detect contact (the sim's
  1.0 N pad-force threshold has no real counterpart with this mock-up). Also, the start gate (2 mm) never passed because
  of the 18 mm lag, so every run waited the full 2 s timeout, closed only from y = +25 mm and hit
  the y = +150 mm give-up rule before lifting.
- Changes (v2; v1 kept in `archive/rule_c_real_v1.py`): tracker output converted to the arm frame
  with `belt_to_arm`; target led by the arm lag (`--lag-s 0.20`) on top of `tau_ff`; start gate
  compares the measured TCP with the lag-corrected target, tolerance 4 mm; position grasp: close
  to `--grip-mm 21` (sushi 25 mm) and lift even without detected contact (the lag test still stops
  earlier if it fires). Sim check unchanged: 5/5.
- Real run 4 (v2): triggered at y = -152 mm, but the start gate again timed out (2 s): while the
  hand tracks the sushi the measured TCP settles 4-7 mm short of the target in x (towards the
  base) and ~7 mm low, a steady servo error under gravity (the static check showed the same,
  ~4 mm). Closing therefore started at y = +56 mm and the give-up rule fired at +152 mm with the
  gripper at 25 mm, before the grip gap was reached. Fix: gate tolerance 10 mm (with it the gate
  would have passed at y ~ -90 mm, about 1.5 s earlier).
- **Real run 5: first successful grasp on the moving belt.** Trigger at y = -227 mm, align at
  -181, gate passed after 1.6 s (error hovering at 8-10 mm), descend at -44, close at -30,
  position grip at 21 mm, lift at y ~ +100 mm; the front frames show the sushi held in the air
  during the 2 s hold, then put back on the belt and released. Full cycle 10.5 s.
- Observations: during the close the tracked sushi centre drifted ~33 mm towards the base (the
  fingers partly hide the sushi and shift the blob), and the hand followed it; it still worked.
  Remaining slowness: gate (error noise near the 10 mm limit) and the 2 s hold. Changed: gate
  12 mm for 0.15 s, timeout 1 s, hold 0.8 s (`--gate-err-mm`, `--gate-s`, `--gate-timeout-s`,
  `--hold-s`).
- User feedback on run 5: the 21 mm grip squeezed the sponge too hard; grip gap raised to 23 mm.
  Added `--episodes N` (repeated attempts in one session; after each one the user types the
  result, saved to `logs/rule_c_real_<stamp>_results.csv`) for a success-rate measurement.
- **10-run session (grip 23 mm): 9/10 lifted and put back** (`rule_c_real_20261219_234746_*`).
  Cycle 6.4-10 s; the gate timed out once. User observations: the gripper sometimes moves while
  closing and pushes the sushi; it often grips towards one end instead of the middle.
- Log analysis: (1) while the fingers hide part of the sushi the tracked centre drifts sideways,
  up to 50-74 mm in runs 3, 6, 10, and the hand followed it during the close; (2) measured TCP
  minus tracked sushi during the close was consistently about (-6, +5) mm in the arm frame
  (towards the base and downstream): the servos' steady error plus residual lag.
- Changes (v3; v2 in `archive/rule_c_real_v2.py`): the track is locked when the gate passes
  (from then on the sushi is predicted from the last clean estimate and the tracked velocity,
  the camera is ignored until the lift); the TCP error averaged during the align phase is
  subtracted from the grasp target (clipped to 15 mm, logged as `servo_corr_mm`). Sim check with
  both enabled: 10/10.
- **Session with v3 (`rule_c_real_20261220_003647_*`): 3/6 recorded** (7th episode ran, no result
  typed). The measured TCP now stays within ~3 mm of the locked sushi estimate, so positioning in
  the model is fixed. All failures (ep 4-7) were sushi lying along the belt (tracked yaw 60-90 deg,
  hand yaw -12 to -31 deg); successes were across or diagonal (hand yaw -70 to -111 deg). The user
  saw the gripper strongly offset on the 90-deg sushi; the front frames show the fingers on the
  far side of / downstream of the sushi although FK says centred.
- Yaw check: a box-silhouette fit (project the 3D box, maximise overlap with the hull) was tried
  against the moment method on the run2 recording: not better (along-belt spread 10.9 vs 8.7 deg),
  so the moment method stays (`YAW_METHOD` in `front_tracker.py`). Both read the "along" sushi at
  ~80 deg.
- Hypothesis: the real finger centre is not on the model TCP; the belt-to-arm fit was made only at
  hand yaw -90 deg and a 12 mm gap, so an offset in the gripper frame (or an asymmetric finger
  motion) was absorbed into the frame shift and reappears at other yaws/gaps. Test: `tcp_check.py
  --points 300 0 --yaws -90 0 -45 --gaps 12 35`, then `--fit-gripper` on both check files: model
  R(rot)(ruler + shift) = FK + R(yaw)[a0 + k(gap - 12 mm), b0] (recovers synthetic offsets exactly).
- Resolved without that test: the user confirmed both fingers move (symmetric gripper) and saw the
  hand drift away from the near belt edge while descending. Commanded hand x during the close,
  along-belt sushi: v2 288-317 mm (3/4 lifted), v3 324-343 mm and still rising (0/4). Two v3
  causes: the servo correction jumped the target 6-11 mm outward at the descent, and the locked
  track extrapolated the tracker's noisy sideways velocity (~+10 mm/s for an along-belt sushi).
- Changes (v4): the locked velocity keeps only its component along the belt direction (belt +y
  mapped into the arm frame); the servo correction is off by default (`--corr` to enable).
  Sim check 5/5.
- **v4 session (`rule_c_real_20261220_010107_*`): 9/10 lifted and put back, 1 dropped**, with mixed
  orientations (across, diagonal, along the belt: tracked yaw -62 to 83 deg; along-belt 2/3).
  The hand no longer drifts during the close (commanded x changes by 3-4 mm, was up to 74 mm in
  v2 and +14 mm in v3); no gate timeouts; cycle 6.3-9.6 s (median ~6.5 s). The drop (ep 5,
  yaw 69 deg) had the largest TCP-sushi x offset (-10.6 mm vs -5 to -7 mm otherwise) with the sushi
  near the far side (x = 321 mm).

| Session | Version | Lifted | Notes |
|---|---|---|---|
| runs 1-3 | v1 | 0/3 | no contact sensing on the sponge, late close |
| run 4 | v2 | 0/1 | gate timeout, close too late |
| run 5 | v2 | 1/1 | first success, 21 mm grip too tight |
| 10-run | v2 (23 mm) | 9/10 | hand followed tracker drift while closing |
| 7-run | v3 | 3/6 | servo correction + sideways lock velocity pushed hand outward |
| 10-run | v4 | 9/10 | 1 drop; along-belt sushi now work |

**Naming for the report (agreed with the group lead, 2026-12-20): "Scripted grasp baseline on the
real arm, with fixed opening".** The real controller keeps the shared GraspController pipeline of
groups A/B/C (tracking, approach, start gate, lift), but its stop rule is a fixed opening relative
to the camera width (width - 2 mm = 23 mm), i.e. the group A/B rule (`FixedOpening(rel=True)`).
Rule C proper (stop at a 1.0 N pad force) was not tested: the sponge mock-up gives no measurable
force or gripper lag (the lag-contact test stayed armed but never fired in 20 runs). Testing C
needs a contact signal: a stiffer mock-up (then the existing lag test can fire), pad compression
from the wrist camera (as the sim PadSensor), or servo current (current reading resolution
too coarse, stuck at 0.014 A).

## Step 7: learned policies D and E

- Models from Steven's release `eval-r3-082-2026-12-19` (final material r3_082): D = Diffusion
  Policy (ResNet18, 279 M parameters), E = D plus a PPO residual. Inputs: front and wrist images
  320x240, a 30-dim state (7 joints, 8 tracker features, last 5 steps of gripper opening, pad
  compression and sushi width), grip force; output: 9-dim (target relative to the tracked sushi
  or absolute, yaw, gripper, mode flag), turned into joints by IK.
- Environment `D:\Pendulum-data\RPL` (Python 3.12, torch 2.15 + CUDA 13.2, LeRobot 0.7.0).
- Sim on the laptop (final ball-sushi material, about 40-60 min per episode): E 1/2 on-plate.
- Inference on the RTX A2000 8 GB: 243 ms per call at DDIM 10, 125 ms at DDIM 5, against a
  33 ms control step. Steven evaluated with a new inference every step, which the simulation can
  wait for but the belt cannot. Real deployment needs action chunking (execute 8-16 of the 64
  predicted steps) with inference running in the background, then re-validation in sim.
- Step 7a (data for an offline transfer test): `rule_c_real.py --record-raw` saves clean front and
  wrist frames (every frame, monotonic timestamps) plus per-step state (measured and commanded
  joints, gripper gap, tracker estimate in the arm frame) to `D:\Pendulum-data\real_rec\<stamp>\`
  while the baseline runs. Problem found: the two AVerMedia PW315 cameras cannot be open at the same
  time (whichever opens second is refused, also with MJPG and at 320x240; MSMF backend sees neither).
  Likely USB bandwidth on a shared hub/controller. D/E need both cameras at once, so this must be
  solved first.
  Fixed by plugging both cameras directly into separate laptop USB ports (no hub): both open
  together at 30 fps (front = index 2, wrist = index 1, unchanged).
- Raw recording for 7b: `D:\Pendulum-data\real_rec\20261220_015901` (baseline, 10 episodes, 8 lifted /
  2 dropped, 5704 front + 5682 wrist frames, 931 MB).
- Step 7b, open-loop transfer test (`offline_policy.py`, D r3_082, DDIM 10, re-queried every step,
  ~0.26 s per step): at every control step of the recording the real images and state are fed to D
  as in `eval_policy_fragile.py`; pad compression = 0 (not measured), sushi width = 25 mm constant.
  D's 9-dim action is turned into a TCP target and compared with the sushi and with the
  baseline's commanded hand. 1076 steps over 10 episodes:

| Phase | Steps | D target - sushi, xy (median mm) | D target - baseline hand (median mm, x y z) | D yaw - baseline yaw (median) | D / baseline gripper (sim 0-100) |
|---|---|---|---|---|---|
| approach | 122 | 147 (D moves there gradually) | (-3.5, 30.0, -0.8) | 8.8 deg | 14 / 25 |
| align | 142 | 18 | (-2.5, -0.3, 7.3) | 4.3 deg | 28 / 27 |
| descend | 50 | 4.7 | (-0.4, -14.2, -6.2) | 2.6 deg | 28 / 27 |
| close | 300 | 7.2 | (-0.6, -13.3, -1.0) | 3.6 deg | 35 / 46 |
| settle | 50 | 9.0 | (-0.6, -11.9, -1.1) | 4.3 deg | 59 / 59 |
| lift | 183 | 9.0 | (-4.4, 2.2, -16.0) | 10.1 deg | 62 / 59 |

- Reading: on real inputs D aims at the sushi (5-9 mm during descend/close/settle), matches the
  baseline's yaw within 3-4 deg and ends the close at the same opening (sim 59 = 23 mm), closing
  more slowly. It sits ~12-14 mm behind the baseline along the belt because the baseline leads by the
  measured 0.2 s arm lag and D only by the sim's TAU = 0.12 s: deployment must add that lead.
  `free_flag` >= 0.5 on 18-40 % of steps (switches to absolute targets; check in closed loop).
- Image ablation: with constant gray images the targets change by only ~2 mm and the yaw error
  rises from 3-4 to ~7 deg; with images from another episode the outputs are essentially unchanged.
  So D relies mainly on the state (tracker features, joints), which is why the real-vs-sim image
  gap matters little here; the images mostly refine the yaw. Caveat: open loop on the baseline's
  trajectory (no compounding errors), one recording, sponge mock-up.
- Step 7c, real timing in sim (`sim_async_eval.py`, results in `logs/sim_async/`): chunked
  asynchronous execution (an inference from step k delivers its 63-step chunk at k + L, L = 8 steps
  = 0.24 s; actions for k+L, k+L+1, ... are executed until the next chunk; a new inference starts
  every 8 steps), the real arm lag emulated as a 6-step (0.2 s) actuation delay, and the compensation
  as an extra 0.2 s lead of the tracking base. Run on `FragileSushiEnv` (spring pads, split sushi)
  because the final ball-sushi material takes 40-60 min per episode on the laptop; D r3_082 was
  trained on the ball sushi, so absolute rates here are only for comparing the timing settings.
- 7c first results (FragileSushiEnv, 0.08 m/s, t 0.5, seeds 50000-50009):

| Setting | Success | Failures |
|---|---|---|
| A: new inference every step (as Steven's eval) | 2/10 | 4 off plate (episode timed out), 3 pushed, 1 place_bad |
| B: async chunks, latency 8 steps | 8/10 | 2 dropped |
| C: B + 6-step actuation delay (arm and gripper) | 3/10 | 7 pushed |
| D: C + 0.2 s tracking lead | 3/10 | 4 pushed, 1 dropped, 1 place_bad, 1 off plate |

  Chunked execution does not hurt; here it helps (Diffusion Policy is built to execute chunks;
  re-querying every step makes D hesitate until the episode times out). The actuation delay is the
  real problem and the lead alone does not repair it. A 6-step pure delay on everything may be too
  pessimistic (step 3: arm 3-4 frames, gripper 2): sweep with separate arm / gripper delays next.
- Delay sweep (async chunks, 20 episodes each, seeds 50000-50019; arm / gripper delay in steps):

| Arm / gripper delay | Lead | Success | Failures |
|---|---|---|---|
| 0 / 0 | - | 12/20 | 6 dropped, 2 pushed |
| 0 / 0 | 0.13 s | 9/20 | 10 pushed, 1 dropped |
| 0 / 0 | 0.2 s | 6/20 | 13 pushed, 1 dropped |
| 4 / 2 | - | 8/20 | 12 pushed |
| 4 / 2 | 0.13 s | **20/20** | - |
| 6 / 2 | - | 7/20 | 13 pushed |
| 6 / 2 | 0.2 s | **20/20** | - |
| 6 / 6 (10 episodes) | 0.2 s | 3/10 | mixed |

  The lead must match the arm delay (lead without delay overshoots and pushes the sushi); with a
  matched lead the arm delay is harmless as long as the gripper delay stays short (2 steps, as
  measured in step 3). A delayed gripper (6 steps) is not repaired by the lead. Chosen for the real
  arm: async chunks (latency 8, new inference every 8 steps) + lead 0.2 s (the measured arm lag).
  Not explained yet: the matched delay + lead settings beat the no-delay setting (20/20 vs 12/20).
- Ball-sushi validation of the chosen setting (arm 6 / gripper 2 / lead 0.2 s), 0.10 m/s, seeds
  50000-50009, 5 parallel workers (3 GPU, 2 CPU inference), 62-83 min per episode
  (`logs/sim_async/balls_async_L8_E8_d6g2_lead0.2_s*.csv`): **1/10** on the plate
  (6 dropped, 2 missed, 1 pushed), against Steven's every-step D 6/10 on the same seeds:

| Seed | 50000 | 50001 | 50002 | 50003 | 50004 | 50005 | 50006 | 50007 | 50008 | 50009 | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Steven, every step, no delay | 0 | 1 | 0 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 6/10 |
| async L8 E8, delay 6/2, lead 0.2 | missed | dropped | dropped | dropped | pushed | 1 | dropped | dropped | missed | dropped | 1/10 |

  Reading: the timing setting chosen on `FragileSushiEnv` (20/20 there) does not carry over to the
  ball sushi D was trained on. Most failures are drops, and the sim episode includes the transfer
  to the plate, so part of them may happen after the lift (on the real arm the scripted ending takes
  over after the lift). Not separated yet: chunked execution itself vs the delay + lead. Diffusion
  sampling is random, so per-seed agreement is not expected; only the totals compare.
- Ball-sushi reference for the comparison: Steven's every-step D results per seed
  (`evals/2026-12-19_r3_082/policies/D_v*_episodes.csv`, rescored on-plate): 0.05 m/s 6/10,
  0.10 m/s 6/10, 0.15 m/s 9/10 = 21/30. The chosen timing setting will be run on the same seeds at
  0.10 m/s (`sim_async_eval.py --balls`) instead of re-running the reference.
- Step 7d, real runner `d_real.py` (runs in the policy env `D:\Pendulum-data\RPL`, which also
  drives the arm): background inference thread on the newest 2 observations, chunk[k - k0]
  executed at step k (the real latency is skipped automatically), new inference at least 8 steps
  after the last, tracking base led by 0.2 s, tracker through `belt_to_arm`, sushi centre z =
  belt + 12 mm, absolute (free) targets shifted by the sim - real sushi height (-9 mm), pad
  compression 0, width 25 mm. Safety: hand target speed limit 0.35 m/s, TCP floor 15 mm above the
  belt (the workspace guard stops at 14 mm), gripper cap sim 70 (17 mm), IK error check. D runs from
  the moment the sushi is seen upstream until it is lifted (TCP 40 mm above the sushi centre with
  the gripper closed, 5 steps), then the baseline's scripted ending (hold 0.8 s, set back on the
  belt, open, retreat). `rule_c_real.py` cameras now expose their newest frame (`last_frame`).
- 7d code check in sim (`d_real.py --backend sim --lead 0`, the same controller, state builder and
  chunk schedule through CommandLayer + SimCello, FragileSushiEnv 0.08 m/s, emulated latency 8):
  5/5 lifted and put back (`logs/d_sim/`). 
- 7d dry run 1 (`logs/d_dry_20261220_064107_*`, arm still, one sponge sushi passing): cameras,
  tracker and inference work (324 ms per inference), two problems:
  1. The control loop stalled ~250 ms at every inference: the CUDA copy of the observation in the
     main thread waited for the running inference, so execution was effectively synchronous.
     Fix: the main thread keeps the raw observation on the CPU; normalization and the GPU copy
     run in the inference thread. Replay of the 7b recording through the thread in real time:
     step work <= 29 ms, chunks now start at index ~8-15 as intended.
  2. D stayed in its waiting (free) mode for the whole pass, aiming at ~(230, 10, 140) mm instead of
     the sim home (270, -30, 145). In sim, D waits at home and switches to tracking when the sushi
     reaches y ~ -230 mm. Search on the 7b recording (free flag on the pre-grasp steps): no effect
     from sushi width, yaw, lateral position, velocity, gripper state, gray or sim images. Cause:
     joint 3 (forearm roll). D's training set has it within +-0.03 deg (MIN_MAX normalization), the
     real reading is 0.1 deg -> normalized ~4 instead of -1..1. With joint 3 set to 0, D tracks from
     the first step (episode 2: free 0.90 -> 0.00). Fix: joint 3 fed as 0 and the whole state
     clipped to the training min/max. The 7b numbers above were made with the out-of-range joint 3
     (they are open loop on the baseline's motion, where D followed once the arm moved).
  Sim check after both fixes: 3/3. 
- 7d dry run 2 (`logs/d_dry_20261220_065347_*`; raw recording deleted 2026-12-20):
  loop step median 31 ms, max 63 ms; 15 inferences at 295 ms; executed chunk index 7-15 (latency
  skipped as intended). D switched to tracking at the first chunk (sushi at y = -227 mm) and stayed
  there: targets on the belt line (x 292-304 mm vs sushi 295-303 mm), ~25-30 mm ahead of the sushi
  along the belt (= (TAU + lead) x belt speed), gripper pre-closed to sim 27-28 (~39 mm), yaw
  turned to the sushi. With the arm held still the target height alternates between chunks
  (80-120 mm), expected because D's own motion never shows up in its state.
- 7d real run 1 (`logs/d_real_20261220_065837_*`, raw recording under `D:\Pendulum-data\real_rec`,
  sponge sushi, yaw ~15 deg): **lifted and put back (1/1)**, the first grasp by the learned policy on
  the real arm. Timeline: seen at y -267 mm; first chunk 0.5 s later (tracking mode at once); hand
  over the sushi and descending by t+1.2 s; at belt height (TCP target z 57 mm = the 15 mm floor)
  from y ~ -98 mm; gripper closed gradually from sim 29 to the cap 70 (gap 38 -> 18 mm) over ~1.7 s
  while the hand followed the sushi and moved it ~120 mm inward across the belt (toward the sim
  plate side, -x / +y) at belt height; then free mode, lift, lift detected at TCP z 115 mm, scripted
  put-back. Loop step median 31 ms (one 172 ms step). Notes: D asked for more closing than the cap
  (sponge squeezed from 25 to ~18 mm), and dragged the sushi along the belt before lifting.
- 7d real session, 10 episodes (`logs/d_real_20261220_070439_*`, raw recording
  `D:\Pendulum-data\real_rec\d_20261220_070439`, sponge sushi, mixed orientations, same settings):
  **5/10 lifted** (episodes 2, 3, 5, 6, 9), 1 dropped after the lift (7), 4 not lifted (1, 4, 8, 10).
  Scripted baseline on the same setup: 9/10. Episode 2 was lifted but the lift detector did not fire
  before the sushi passed y = 150 mm, so the abort routine opened the gripper instead of the put-back.

| Ep | Sushi yaw (deg) | Result | TCP - sushi xy when the gripper closed (mm) |
|---|---|---|---|
| 1 | 67 | not lifted | 10 |
| 2 | 13 | lifted (released by the abort) | 8 |
| 3 | 4 | lifted | 9 |
| 4 | 15 | not lifted | 13 |
| 5 | -1 | lifted | 8 |
| 6 | -77 | lifted | 9 |
| 7 | -35 | dropped | 1 |
| 8 | -28 | not lifted | 12 |
| 9 | 2 | lifted | 8 |
| 10 | -86 | not lifted | 10 |

  Every episode: tracking mode from the first chunk, descent to the belt, gripper at the cap (sim 70,
  ~18 mm) in 9/10, inference 264-291 ms, loop step median 31 ms (p99 63 ms). Closing position and
  height look the same in lifted and failed episodes (8-13 mm from the tracked centre, TCP 50-54 mm),
  so the failure cause is not in these numbers; to check in the recordings (drag along the belt
  before the lift is the main suspect).
- Arm lag (user observation: "quite laggy"): the measured TCP follows the commanded hand with a best
  time shift of 4 steps (0.13 s) in 9/10 episodes; while D is in control the TCP trails the command
  by a median 15-21 mm, up to ~60 mm during fast moves. D's targets jump between chunks and the hand
  speed limit (0.35 m/s) plus the servo lag smooth them out.
- Failure analysis of session 1 (from the per-step log): in every episode the gripper closed to
  ~17 mm at belt height and D then switched to free mode to lift. In the lifted episodes the TCP
  rose steadily (e.g. ep 9: 58 -> 80 -> 98 mm in 0.5 s); in the failed ones the chunks alternated
  between free (go up) and tracking (stay at the belt), the TCP bobbed between 53 and ~75 mm and the
  belt pulled the sushi out of the fingers (tracked sushi moving away from the TCP along the belt).
  Separately, at the close the TCP sat ~10 mm downstream of the tracked sushi centre in every
  episode, consistent with the 0.2 s lead being larger than the measured 0.13 s lag.
- `d_real.py` v2 (v1 in `archive/d_real_v1.py`), the same D:
  1. lift latch: once the gripper is closed (sim > 45) and D asks to go up in free mode, the lift is
     committed: tracking-mode chunks keep the last free xy, the target never goes down, the grip
     never loosens (`--no-lift-latch` turns it off). This constrains D after the grasp; report it
     as "D + lift latch", not as plain D;
  2. lead 0.13 s (measured) instead of 0.2 s;
  3. lift detection at 30 mm above the sushi centre (was 40; ep 2 of session 1 was carried past
     the give-up line before the detector fired).
  Sim check: 5/5.
- Front camera bumped before the v2 session; re-mounted with `front_pose_live.py` and recalibrated
  with `calibrate_front_extrinsics.py` (board at the same measured spot, origin (237.2, -133.7) mm,
  z 46 mm; 20 corners, RMS 0.29 px; old file in `archive/camera_front_extrinsics_20261220_before_bump.json`).
  New pose vs the old: +15 / -14 / -1 mm, 1.5 deg; vs the sim camera: 24 mm, 1.9 deg (training
  randomization +-2-3 cm, +-3-5 deg). Belt outline reprojects onto the real belt ends. The tracker
  reads the new extrinsics; `belt_to_arm` is unchanged (it relates the belt frame to the arm).
- v2 on the real arm after the recalibration (lead 0.13 s + lift latch; `logs/d_real_20261220_162132_*`,
  `..._162400_*`): 0/2, the fingers came down on the sushi and pushed it instead of closing around
  it (user observation); the logs look like a normal grasp relative to the tracked centre.
  Control A, scripted baseline on the same camera calibration (`logs/rule_c_real_20261220_162800_*`):
  2/2 -> the recalibration is fine. B, the same v2 with lead 0.2 s (`logs/d_real_20261220_163019_*`):
  **5/5 lifted** (ep 2 lifted, then released by the give-up abort at y = 150 mm before the lift
  detector fired). So the lead was the cause: 0.13 s is the measured TCP lag, but 0.2 s centres the
  fingers on the sushi (it also covers the tracker latency left after its own 0.06 s compensation).
  Inference 360-400 ms in this session (265-290 ms in the morning; laptop power state suspected).
- User observation in B: D starts closing on the way down, so the fingers arrive too narrow and the
  aim has to be very precise; the sponge still gets grasped because it is elastic. The log agrees:
  the gripper command rises from sim 27 to 39-46 during the descent and the opening is 31-35 mm when
  the TCP reaches grasp height, over a 25 mm sushi (3-5 mm per side).
- `d_real.py` v3 (v2 in `archive/d_real_v2.py`):
  1. lead default back to 0.2 s;
  2. pre-close guard: the gripper command is capped at the teacher's pre-close opening (width +
     14 = 39 mm, `--preclose-mm`, 0 = off) until the TCP is within 8 mm of the grasp height; below
     that D's own gripper command is used. Another constraint on D (report: "D + lift latch +
     pre-close guard");
  3. once the lift latch is set, the give-up abort is skipped and the lift counts at 20 mm above
     the sushi centre.
  Sim check (guard inactive in sim): 3/3.
- v3 real session (`logs/d_real_20261220_164141_*`, raw recording under `D:\Pendulum-data\real_rec`,
  9 episodes logged): **7/9 lifted and put back, 2 dropped after the lift (9/9 lifted)**; inference
  266-315 ms. Pre-close guard worked (opening 39 mm on arrival in every episode).
- User observation: the fingers often move the sushi while closing. Log, in the hand frame (closing
  axis = hand yaw direction):
  1. the sushi centre sat 2-12 mm off the TCP along the closing axis in every episode, so one finger
     touches first and pushes the sushi until the other arrives. Fingers closing across the belt
     (hand yaw ~0): sushi 2-7 mm beyond the TCP = the arm settling 5-7 mm short toward the base
     (step 6). Fingers closing along the belt (hand yaw ~ -90): TCP 5-12 mm downstream = the 0.2 s
     lead slightly too large there (0.13 s made the fingers land on the sushi, so kept);
  2. D kept turning the wrist while the fingers closed: 14-37 deg in episodes 2, 6, 7, 9 (ep 9, a
     drop, turned the most), twisting the sushi.
- `d_real.py` v4 (v3 in `archive/d_real_v3.py`): yaw hold (the wrist yaw is frozen from the moment
  the TCP is down at grasp height; `--no-yaw-hold`) and a +6 mm x offset on the real TCP targets
  for the servo sag (`--x-offset-mm`). Sim check (yaw hold active, no offset): 3/3.
  Constraints on D now: lift latch, pre-close guard, yaw hold.
- Step 7d real sessions so far (sponge sushi, mixed orientations; "lifted" = sushi off the belt):

| Version | Session | Settings | Lifted | Put back | Notes |
|---|---|---|---|---|---|
| v1 | d_20261220_065837 | lead 0.2 | 1/1 | 1/1 | first real grasp by D |
| v1 | d_20261220_070439 | lead 0.2 | 6/10 | 5/10 | 4 pulled out while the lift bobbed |
| v2 | d_20261220_162132, _162400 | lead 0.13, lift latch | 0/2 | 0/2 | fingers landed on the sushi (after camera recalibration) |
| baseline | rule_c_real_20261220_162800 | scripted, v4 | 2/2 | 2/2 | camera check |
| v2 | d_20261220_163019 | lead 0.2, lift latch | 5/5 | 4/5 | ep 2 released by the give-up abort |
| v3 | d_20261220_164141 | + pre-close guard | 9/9 | 7/9 | 2 dropped after the lift |

- Report GIFs (`make_gif_d.py`, front + wrist side by side with phase, D mode and gripper gap):
  `renders/gif/d_v1_first_success.gif`, `d_v1_ep8_bobbing_lift.gif`, `d_v3_ep1_success.gif`,
  `d_v3_ep9_twist_drop.gif`.
- Still missing for the real state: pad compression (no compliant pads or measurement yet), and
  the sim wrist camera must use the measured wrist mount and FOV.

---

## Files

| File | Purpose |
|---|---|
| `mapping.py`, `mapping.json` | joint and gripper mapping (mirror option) |
| `command_layer.py` | clamp, slew limit, workspace guard |
| `cello_io.py` | real / dry / sim backends, monitor, port detection |
| `runner.py` | 30 Hz loop with logging |
| `run_trajectory.py`, `verify_layer.py` | trajectory replay; layer check in sim |
| `calibrate_intrinsics.py`, `capture_handeye.py`, `solve_handeye.py` | camera calibration |
| `camera_align.py`, `calibrate_front_extrinsics.py`, `front_pose_live.py` | front camera mount |
| `front_tracker.py` | sushi tracker (live, record, replay) |
| `goto_marker.py`, `grasp_static.py` | wrist-camera tests |
| `rule_c_real.py` | scripted baseline controller (sim check, dry run, real; `--record-raw`) |
| `d_real.py` | step 7d policy D on the real arm (sim check, dry run, real; `--record-raw`) |
| `sim_async_eval.py` | step 7c policy D in sim with real timing (async chunks, delay, lead; `--balls`) |
| `offline_policy.py` | step 7b open-loop policy test on a raw recording |
| `make_gif_d.py` | report GIFs of policy-D episodes from raw recordings |
| `make_gif.py` | report GIFs from recorded sessions (`renders/gif/`) |
| `tcp_check.py` | absolute TCP accuracy check by ruler (belt-to-arm transform fitted from it) |
| `real_scene.json`, `camera_*_intrinsics.json`, `camera_*_extrinsics.json` | measured scene and cameras |
| `logs/`, `renders/` | run logs, recordings, check images |

### 7d v4 real session (`logs/d_real_20261220_190303_*`, raw `D:\Pendulum-data\real_rec\d_20261220_190303`)

2 episodes, both lifted but the user marked them "dragged" (sushi pulled along the belt while clamped).

Trace analysis (TCP vs tracked sushi, 15 Hz):
- Approach and descent were fine: TCP within 1-4 mm of the sushi in x, 4-7 mm ahead in y, yaw hold engaged (-68.7 / -88.2 deg).
- D then closed slowly (grip command 37 -> 70 over 1.5 s) while riding with the belt; this part did not move the sushi.
- The drag came after contact: D's chunks switched between free and tracking several times (ep1 t=4.67-5.8 s, ep2 t=3.27-4.13 s) while the hand was still at belt height. Each switch moved the hand 10-20 mm in x (ep2: 276 -> 298 -> 319 -> 291 mm) with the sponge clamped, and the sushi was dragged across the belt (tracked sushi x 299 -> 334 mm). The lift latch only engages when D asks to go up, so it did not cover this window.

### 7d v5 change: grip lock

- From the moment the TCP is at grasp height and the measured gripper command reaches the contact value (`(52.3 - width_mm)/0.5 - 2`, about 52.6 for 25 mm), D no longer moves the hand sideways: xy moves with the belt velocity measured at contact, z never goes down, the grip never loosens.
- If D has not started the lift 1.0 s after contact, the lift is forced (z target mid + lift_mm + 15 mm). xy keeps riding the belt until the hand is 12 mm above the contact height, then the lift latch logic applies as before.
- `--no-grip-lock` disables it (ablation). v4 kept as `archive/d_real_v4.py`.
- Sim check (seeds 50000-50004): v5 3/5, v4 3/5 on the same seeds; the 2 failures (50000, 50004) are the same in both and never reach grasp height (no grip lock), so they are not caused by the change. Earlier v3/v4 sim checks used only 3 seeds.
- In the report the controller is now: D + lift latch + pre-close guard + yaw hold + grip lock (+ x offset).
- User feedback after v5 analysis: "it clamps too tight, that's why it takes so long". In the v4 session D closed to grip 70 = 17.5 mm gap on the 25 mm sponge (7.5 mm squeeze), ramping over ~1.5 s; the baseline (9/10) stops at a 23 mm position grasp.
- v5 grip cap (real): `--grip-mm 22` (default) caps the command at (52.3 - 22)/0.5 = 60.6, about 3 mm squeeze. After the grip lock the command goes straight to that cap instead of following D's slow ramp, and the forced lift comes 0.6 s after contact (`--grip-lift-s`). `--grip-mm 0` restores `--grip-max`. Sim keeps grip_max 70 and 1.0 s (sim run unchanged: 3/5 on seeds 50000-50004, same 2 failures).

### 7d v5 real session (`logs/d_real_20261220_191526_*`)

6 episodes: 5/6 lifted and put back (1 fail), but 3 of the 5 marked "not exactly aligned" by the user. Grip lock + 22 mm cap: forced lift 0.6 s after contact in all 6, lift at TCP z 92-95 mm, no drag reported.

Alignment at contact (median of the 0.4 s before the grip lock; ideal hand yaw = sushi yaw + 90 deg mod 180):

| ep | result | yaw error (deg) | TCP-to-sushi along belt (mm) | across sushi (mm) |
|---|---|---|---|---|
| 1 | y, not aligned | -10.6 | -6.4 | -5.9 |
| 2 | n | 15.3 | +4.7 | 4.6 |
| 3 | y | -28.0 | -6.5 | -5.6 |
| 4 | y, not aligned | 25.3 | -12.6 | -6.6 |
| 5 | y | -5.0 | -5.1 | -3.2 |
| 6 | y, not aligned | -22.1 | -7.1 | -5.4 |

- In 5/6 the TCP sat 5-13 mm ahead of the sushi along the belt when the fingers closed (39 mm opening on a 25 mm sponge leaves 7 mm per side), so one finger reached it first.
- The tracked sushi yaw kept turning during the final approach in those episodes (ep3 21 -> 41 deg, ep4 81 -> 56 deg), while it stayed constant in ep5, the one with the smallest offset: the yaw errors look like a result of the push, not of D's yaw.

### 7d v6 change: low-height aim shift

- `--low-y-offset-mm -6` (default, real only): once the TCP is at grasp height and before contact, tracking-mode targets are shifted 6 mm upstream. Not applied during the descent (lead 0.13 there put the fingers on top of the sushi). v5 kept as `archive/d_real_v5.py`. Sim unaffected (offset 0): 2/3 on seeds 50000-50002, same as before.

### 7d v6 real session (`logs/d_real_20261220_200046_*`)

10 episodes: 8/10 lifted and put back. ep1 "picked but dragged": grip lock at 3.5 s but the sushi was already at y 0.15 m, the give-up rule aborted 0.33 s later, before the forced lift. ep9 n.

Offset at contact (tracked sushi minus TCP, along belt): median about -3 mm (v5: -5 to -13 mm); ep7 -13.7, ep9 -8.5. The user confirmed "the offset still exists but not that big".

Yaw: the tracked sushi yaw near contact is not reliable. It drifts by 10-35 deg as the hand comes down (occlusion by the fingers), always toward the hand's direction. Using the sushi yaw seen while the TCP is still above 120 mm instead:
- D's hand yaw is within 6 deg of the perpendicular closing yaw in 14/16 episodes over the v5 and v6 sessions. The v5 "yaw errors" of 10-28 deg were mostly this tracking artefact.
- The 2 exceptions (v6 ep5 / ep6) are sushi at -22 / -32 deg: outside the training range of the yaw feature (sin 2yaw in [-0.497, 1], i.e. yaw -15..105 deg), D was 37 / 70 deg off.

### 7d v7 changes

- No give-up abort once the grip lock is on (fixes v6 ep1).
- `--low-y-offset-mm` default -6 -> -9.
- Yaw guard (`--yaw-guard-deg 20`, real only): the sushi yaw is remembered while the TCP is more than 50 mm above the sushi centre; if D's yaw is more than 20 deg from the perpendicular closing yaw (the equivalent nearest D's), the hand follows the perpendicular yaw. Event `yaw_guard_t`. Expected to act only for out-of-range sushi orientations.
- v6 kept as `archive/d_real_v6.py`. Sim (guard and offsets off): 1/3 on seeds 50000-50002. 50001 lifted 18.6 mm, just under the 20 mm success threshold (25 mm in earlier runs); the diffusion sampling is not seeded, so this is run-to-run variation, not the change.

### 7d v7 real session (`logs/d_real_20261220_202421_*`, raw `D:\Pendulum-data\real_rec\d_20261220_202421`) - final D result

**10/10 lifted and put back** (baseline: 9/10). User: "some still shift a little but much better".

| ep | sushi yaw (hand high) | yaw error at contact | offset at contact x / y (mm) | yaw guard |
|---|---|---|---|---|
| 1 | 18.2 | -2.7 | 0.0 / -1.5 | - |
| 2 | 3.7 | -3.4 | 1.4 / 1.3 | - |
| 3 | 52.6 | -2.3 | -2.0 / -0.3 | - |
| 4 | 84.5 | -2.3 | -2.6 / -5.3 | - |
| 5 | -31.9 | 6.7 | 2.3 / -2.5 | on at 0.57 s |
| 6 | -78.0 | 5.7 | -1.7 / 1.3 | on at 0.60 s |
| 7 | -85.4 | -12.5 | -2.0 / -5.7 | on at 0.60 s |
| 8 | 2.0 | 81.1 (*) | -1.0 / -6.0 | - |
| 9 | 5.2 | -1.2 | 0.6 / 3.5 | - |
| 10 | 42.5 | -1.7 | -4.7 / 0.8 | - |

- Offsets at contact: 8/10 within 3 mm in y (v6 median -3 mm, v5 -5 to -13 mm); 3 episodes at -5 to -6 mm.
- Yaw guard acted in 3/10, all for sushi at negative yaw (outside or at the edge of D's training range). In those, the yaw error was 6-13 deg instead of 37-70 deg in v6.
- Lift forced by the grip lock in 10/10: D itself never asked to go up within 0.6 s of contact.
- (*) ep8: the reference yaw (2 deg) and the hand yaw disagree by 81 deg but the grasp succeeded; probably a wrong yaw estimate (near-square blob view) while the hand was high. Not investigated.
- Inference 268-320 ms.

#### D on the real arm, summary of all versions

| Version | Added | Episodes | Put back |
|---|---|---|---|
| v1 | D + lead 0.2 | 11 | 6 |
| v2 | + lift latch (lead 0.2) | 5 | 4 |
| v3 | + pre-close guard | 9 | 7 |
| v4 | + yaw hold, x offset 6 mm | 2 | 2 (both dragged) |
| v5 | + grip lock, 22 mm cap, forced lift 0.6 s | 6 | 5 (3 misaligned) |
| v6 | + low-height y shift 6 mm | 10 | 8 |
| v7 | + y shift 9 mm, yaw guard, no give-up after contact | 10 | **10** |
| baseline (scripted) | - | 10 | 9 |

Report framing: the final controller is D for the approach, descent and closing yaw, with guards around the contact (pre-close cap, yaw hold, grip lock with a 22 mm position grasp, forced lift, lift latch) and two calibration offsets (x 6 mm, y -9 mm at grasp height). D alone (v1) put back 6/11.

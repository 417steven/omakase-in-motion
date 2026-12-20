# sim2real: omakase-in-motion on the real Cello

This folder holds the code, calibration and logs that moved the simulation to the real Cello arm and conveyor belt. A sponge sushi mock-up was used, with the r3_082 models. The full step-by-step record, with every session, every failure and every fix, is in [SIM2REAL_LOG.md](SIM2REAL_LOG.md).

## Results (real arm, moving belt, sushi lifted and put back on the belt)

| Controller | Episodes | Success |
|---|---|---|
| Scripted grasp baseline, fixed opening (`rule_c_real.py` v4) | 10 | 9 |
| Diffusion policy D alone (`d_real.py` v1) | 11 | 6 |
| D with contact guards (`d_real.py` v7, final) | 10 | 10 |

In the final controller, D does the approach, the descent and the closing yaw. Guards handle the moment of contact:
- the gripper stays open until the hand is at grasp height;
- the yaw is held while the gripper closes;
- grip lock: after contact the hand only rides with the belt, the gripper closes to a 22 mm position grasp, and the lift is forced after 0.6 s;
- lift latch: once lifting, the hand never goes back down;
- yaw guard for sushi orientations outside D's training range.

Two calibration offsets are also applied: x +6 mm, and y -9 mm at grasp height.

## Layout

The code was written in this layout and also runs from inside this repo:

```
final-project/
  omakase-in-motion/   this repo (the sim, omakase package, scripts)
  sim2real/            this folder
  hardware-checks/     lab Cello panel code (ArmBus, calibration); needed only for the real arm
```

Paths:
- Models: `D:\Pendulum-data\models\r3_082\` (Steven's r3_082 release).
- Raw camera recordings: `D:\Pendulum-data\real_rec\`. These are not in git.
- The report GIFs are on the laptop under `sim2real/renders/gif/`. They are not in git, because of their size.

## Main files

**Arm I/O and calibration**

| File | Role |
|---|---|
| `mapping.py`, `mapping.json` | sim joint and gripper units to real servo degrees |
| `command_layer.py`, `cello_io.py`, `runner.py` | safe command layer (clamps, slew, workspace guard), real/sim/dry backends, 30 Hz loop |
| `real_scene.json` | measured belt geometry, `belt_to_arm` transform |
| `camera_*_intrinsics.json`, `camera_*_extrinsics.json` | front camera (index 2) and wrist camera (index 1) calibration |

**Policy runners**

| File | Role |
|---|---|
| `front_tracker.py` | front-camera sushi tracker (position, velocity, yaw) |
| `rule_c_real.py` | scripted baseline on the real arm |
| `d_real.py` | D on the real arm: async chunked inference, guards, `--backend sim/dry/real` |
| `sim_async_eval.py` | sim evaluation with real inference timing (chunks, latency, lead) |
| `offline_policy.py` | open-loop D on a recorded session |

**Recording and logs**

| File | Role |
|---|---|
| `make_gif.py`, `make_gif_d.py` | report GIFs from raw recordings |
| `logs/` | per-step control logs (`*_ctl.csv`) and per-episode results (`*_results.csv`) of all real sessions |

## Running D on the real arm

Use the RPL environment (torch + lerobot):

```
D:\Pendulum-data\RPL\Scripts\python.exe d_real.py --backend sim --n 5        # code check in sim
D:\Pendulum-data\RPL\Scripts\python.exe d_real.py --backend dry              # cameras + D, arm still
D:\Pendulum-data\RPL\Scripts\python.exe d_real.py --backend real --episodes 10 --record-raw
```

Keep the laptop plugged in. On battery, inference goes from about 270 ms to about 400 ms.

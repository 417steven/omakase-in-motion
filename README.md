# Omakase in Motion: sim (sushi version)

A MuJoCo simulation of the CSIE5117 final project (team 15) for running the full pipeline:
**sushi conveyor → scripted demos → LeRobotDataset → train ACT / Diffusion Policy → score in sim**.
Get the code and experiment design working in sim before moving to the real arm.

## Results at a glance

The robot picks a fragile rice sushi off a moving belt and puts it on a plate. Everything below is the latest simulation, with the final sushi material (`r3_082`).

![Successful grasp: front and wrist cameras](assets/readme/grasp_success.gif)

*Force rule C (stop at 1 N, close at 10 mm/s), belt at 10 cm/s.*

### 1. The sushi model is fitted to real press tests

<img src="assets/readme/press_fit.png" width="560" alt="Force against press depth: measured points and the fitted ball model"> <img src="assets/readme/ball_sushi.jpg" width="300" alt="1438-ball sushi model under the press plate">

The sushi is 1438 small balls. One material is fitted to two press tests on real sushi (a disk, and a plate the size of the gripper face). It matches the gripper-face test well (RMSE 0.56 N) and is too soft in the disk test (1.95 N). Darker orange means more permanent squash. Details: [fits/2026-12-16_fit_joint29](fits/2026-12-16_fit_joint29/README.md).

### 2. Close fast and stop on force

![On-plate success by belt speed](assets/readme/success_by_belt_speed.png)

| Group | Tracking | When to stop closing | On plate | Mean dent |
|---|---|---|---|---|
| Oracle | computed | force rule using the true sushi state, 0.8 N | **30/30** | 4.7 mm |
| C | computed | pad force reaches 1 N, closing at 10 mm/s | **30/30** | 6.5 mm |
| E | computed | D + PPO residual | 26/30 | 5.1 mm |
| F | learned | learned (Diffusion Policy) | 23/30 | 4.7 mm |
| D | computed | learned (Diffusion Policy) | 21/30 | 4.8 mm |
| A | computed | fixed 18 mm opening, bare fingers | 19/30 | 5.3 mm |
| B | computed | fixed 18 mm opening, soft pads | 17/30 | 4.1 mm |

Success means the sushi ends on the plate in one piece. Closing too slowly, too hard or too softly fails in different ways (the 2 N case does reach the plate, but keeps an 11.8 mm dent):

![Failure cases from the wrist camera](assets/readme/failure_cases.gif)

Details: [evals/2026-12-19_r3_082](evals/2026-12-19_r3_082/README.md).

### 3. Sim-to-real: lag and missing sensors

![Policy D under real-arm timing and inputs](assets/readme/sim_to_real.png)

The real arm reacts 0.13 s late, one inference takes 0.27 s, and there is no pad sensor. Emulating all of this in the sim drops policy D from 24/30 to 0/10. Fine-tuning on the same conditions recovers 4/10. The three fine-tuned models have not been tested on the real arm yet. Details: [evals/2026-12-22_sim_to_real](evals/2026-12-22_sim_to_real/README.md). The real-arm code and logs are on the [`sim2real-real-arm`](https://github.com/417steven/omakase-in-motion/tree/sim2real-real-arm) branch.

**More videos:** [strategies and policies](https://github.com/417steven/omakase-in-motion/releases/tag/eval-r3-082-2026-12-19), [press tests](https://github.com/417steven/omakase-in-motion/releases/tag/press-fit-joint29-2026-12-16).

## What is in this repository

- **Hard sushi (nigiri / tamago) pipeline:** this README. `omakase/`, `scripts/gen_demos.py`, `scripts/eval_policy.py`, `scripts/run_*.sh`.
- **Fragile rice-only sushi** (soft pads, force rule, groups A–F, parameters still to be measured on the real arm): [README_fragile.md](README_fragile.md). Its scene options default to the hard-sushi scene, so both share the same code.
- **Latest results:** `evals/` (strategies, policies, sim-to-real) and `fits/` (sushi material).
- **Report and slides:** `docs/` (up to 2026-12-09, before the final material).
- **Trained models:** on this repository's [Releases](https://github.com/417steven/omakase-in-motion/releases) page, one tar per model (the `pretrained_model` folder only, no optimizer state): `sim-to-real-2026-12-22` (three fine-tunes of D), `eval-r3-082-2026-12-19` (D, F and E on the final material), `models-fragile-2026-12-14` (earlier D, F and E) and `models-hard-2026-12-14` (ACT / Diffusion Policy, hard sushi).
- **Not included (too large for git):** datasets (`data/`, ~7.6 GB), full training outputs (`outputs/`, ~27 GB), per-episode results and videos (`results*/`, `videos/`). They stay on the lab NAS under `Workspace/Steven/omakase_sim` and `Workspace/Steven/omakase_fragile`.
- **Setup:** Python 3.12, `pip install -r requirements.txt` (MuJoCo 4.0, LeRobot 0.7).

```
omakase/scene.py    scene: official Cello URDF + stadium-shaped conveyor + plates + sushi + cameras
omakase/env.py      SushiEnv: 30 Hz, action/state use the same units as the real arm, crush/drop judgment
omakase/expert.py   scripted operator (stands in for Violin): IK + tracks the plate + per-demo operator style
scripts/try_expert.py   run one episode, output mp4
scripts/expert_stats.py expert success rate
scripts/gen_demos.py    generate LeRobotDataset (variants A/B/C)
scripts/eval_policy.py  roll out ACT/DP in sim, score it, output summary.json + mp4
scripts/run_sushi.sh    full experiment pipeline
```

## Correspondence with the real arm

| Item | Real | Sim |
|---|---|---|
| Arm | StarAI Cello (6 joints + gripper) | `servodevelop/fashionstar-starai-arm-ros2` official URDF / STL |
| action | 7 Violin angles | expert IK output (deg) + gripper 0–100 |
| state | 7 actual Cello angles | actual joint angles in sim |
| Feature names | `Motor_0.pos … Motor_5.pos, gripper.pos` | same |
| Control | position servo, "command − actual = force" | MuJoCo `position` actuator, finger force ≈ kp × (command − actual) |
| Gripper opening | URDF 50 mm | 52 mm (2 × 25 mm travel) |
| Cameras | fixed camera (sees pick zone + 15 cm upstream) + wrist camera | `front` + `wrist`, 240×320 |
| fps | 30 | 30 (physics at 600 Hz) |

**gripper.pos convention**: 0 = fully open, 100 = fully closed; 4 units ≈ 1 mm per finger. Each 1 unit of
"command − actual" ≈ 0.1 N of squeeze force.
This direction is my own choice; once calibrated, check whether the real Cello runs the opposite way.

## Task and judgment

- Belt speed: slow / medium / fast = 3 / 5 / 8 cm/s (slide p.13 assumes 5 cm/s)
- Start position: near / mid / far = 6 / 16 / 30 cm upstream (slide p.30: "start from different plates")
- Sushi: `nigiri` (soft, **crushed if squeezed over 2.0 N**), `tamago` (firmer, 3.0 N); orientation 0° / 45° / 90°
- Success = sushi lands on the drop-off plate **and** was never crushed. Also records crushed / dropped / missed / peak grip force / jerk

"Crushing" is modelled with a force threshold, not a soft body (the sushi turns dark brown when crushed).
That is enough to study the "squeeze harder → crush" mechanism. To also study deformation, the next step
is to swap in MuJoCo `flexcomp`.

## Setup

```bash
cd ~/omakase_sim
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install mujoco lerobot imageio-ffmpeg
export PYTHONPATH=$PWD MUJOCO_GL=egl
```

## Usage

```bash
python scripts/try_expert.py 0 media/demo.mp4          # watch one expert demo
python scripts/expert_stats.py 50                       # expert success rate (should be ~100%)
python scripts/gen_demos.py --n 100 --variant A          # 100 successful demos -> data/sushi_A
lerobot-train --dataset.repo_id=local/sushi_A --dataset.root=data/sushi_A \
  --policy.type=act --policy.push_to_hub=false --output_dir=outputs/act_A --steps=40000 --batch_size=16
python scripts/eval_policy.py outputs/act_A/checkpoints/last/pretrained_model --n 30 --temporal-ensemble 0.01
bash scripts/run_sushi.sh                                # all experiments below
```

## Experiments that map to the slides

| Slide | Experiment | How to run it in sim |
|---|---|---|
| p.13 | ACT that only re-plans after 3.3 s vs. temporal ensemble | `eval_policy.py` default vs `--n-action-steps 10` vs `--temporal-ensemble 0.01` |
| p.12 | ACT vs Diffusion Policy | same dataset, `--policy.type=diffusion`; at eval `--ddim-steps 10` |
| p.20 | A original / B angle difference removed / C motor current added | `gen_demos.py --variant A/B/C` (same seed → same episodes); C at eval `--with-effort` |
| p.20 | Deployment safeguard "gripper ≤ actual + X" | `eval_policy.py --grip-cap 20` |
| p.30 | DAgger-lite: add demos for whatever fails | read per_condition in `summary.json`, then `gen_demos.py --speed fast --start far ...` |
| p.24 | Belt speed slow / medium / fast | `eval_policy.py --speed fast` |

## Known gaps vs. the real thing (also worth writing in the report)

- The expert is a script: smoother and more consistent than a human. Operator noise and squeeze depth are randomized, but it still never "can't feel the force".
- Servo kp, belt dimensions, camera positions and sushi dimensions are all estimates; replace them once measured (`SceneCfg`, `TrackCfg`, `SUSHI_TYPES`).
- The arm has gravcomp turned on (the real servo holding torque is high), and arm collisions are off; only the finger pads and palm collide.

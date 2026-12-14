# Omakase in Motion: sim (sushi version)

A MuJoCo simulation of the CSIE5117 final project (team 15) for running the full pipeline:
**sushi conveyor → scripted demos → LeRobotDataset → train ACT / Diffusion Policy → score in sim**.
Get the code and experiment design working in sim before moving to the real arm.

## What is in this repository

- **Hard sushi (nigiri / tamago) pipeline:** this README. `omakase/`, `scripts/gen_demos.py`, `scripts/eval_policy.py`, `scripts/run_*.sh`.
- **Fragile rice-only sushi** (soft pads, force rule, groups A–F, parameters still to be measured on the real arm): [README_fragile.md](README_fragile.md). Its scene options default to the hard-sushi scene, so both share the same code.
- **Final report and slides:** `docs/`.
- **Trained models:** on this repository's [Releases](https://github.com/417steven/omakase-in-motion/releases) page, one tar per model (the `pretrained_model` folder only, no optimizer state): `models-hard-2026-12-14` (ACT / Diffusion Policy, hard sushi) and `models-fragile-2026-12-14` (D, F and E, fragile sushi).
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

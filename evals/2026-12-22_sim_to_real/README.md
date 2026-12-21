# Sim-to-real for policy D (r3_082) — 2026-12-20 to 12-22

On the real Cello arm (sponge sushi, belt ~0.1 m/s), D lifted the sushi 5/10 times, while the scripted grip got 9/10. The real arm differs from the sim in two ways:

- **Timing:** commands reach the motors ~0.13 s late, and an inference takes ~0.27 s. While it runs, the arm keeps executing the previous action chunk.
- **Inputs:** there is no pad sensor, so pad compression reads 0. The sushi width is fixed at 25 mm.

This round emulates both in the ball-sushi sim (r3_082 material), then fine-tunes D to cope with them.

Settings: 0.10 m/s belt, seeds from 50000, `--t 0.5`, DDIM 10 steps. A run counts as a success when the sushi ends on the plate in one piece and not stuck in the gripper (`balls_rescore.py --plate`).

## Results

| Model | Test conditions | On plate |
|---|---|---|
| D | no lag, sim inputs (reference) | **24/30** |
| D | real timing, lead 0.20 s, new inference every 8 steps | 6/30 |
| D | real timing, lead 0.20 s, every 16 / 32 steps | 2/10, 4/10 |
| D | real timing, lead 0.25 s | 2/10 |
| D | real timing, lead 0.13 s (every 8 / 16 / 32 steps; or 0.13 s inference every 4 steps) | 0/40 |
| D | real inputs, no lag | 1/10 |
| D | real timing + real inputs | 0/10 |
| E (D + PPO residual) | real timing, lead 0.20 s | 3/10 |
| D fine-tuned on real inputs | real inputs, no lag | **8/10** |
| D fine-tuned on real inputs | real timing + real inputs | 1/10 |
| D fine-tuned on lagged demos | real timing, lead 0.12 s | **5/10** |
| D fine-tuned on lagged demos | real timing, lead 0.20 s | 3/10 |
| D fine-tuned on lagged demos + real inputs | real timing + real inputs, lead 0.12 s | **4/10** |
| D fine-tuned on lagged demos + real inputs | real timing + real inputs, lead 0.20 s | 3/10 |
| D fine-tuned on lagged demos + real inputs | real inputs, no lag | 0/10 |

"Real timing" = 0.13 s arm lag + 0.27 s background inference. "Real inputs" = pad compression 0, width 25 mm. The lead is how far ahead D aims at the tracked sushi; D was trained with 0.12 s.

Findings:

- **Lead 0.13 s is too short.** With the 0.13 s lag, the hand arrives behind the sushi, and every episode pushes or misses it. Without lag training, use about 0.20 s.
- **The re-plan interval barely matters** (8, 16 or 32 steps).
- **The missing pad and width readings hurt the most.** Fine-tuning on demos with those inputs replaced fixes this completely when there is no lag (1/10 becomes 8/10).
- **Fine-tuning on lagged demos recovers part of the timing loss.** Use lead 0.12 s, the training value, because the lag is now learned. Such a model fails without lag (0/10): it overshoots.
- **Remaining failures are mostly drops after the lift:** the sushi slips during carry, as in the earlier D trace. No fine-tune fixes this.
- **Recommended for the real arm:** `outputs/diffusion_r3_082_D_lagrealin_ft/checkpoints/last/pretrained_model` with lead 0.12 s.

## How it was run

- `scripts/run_lag_sweep.sh`: one process per episode, CPU only, ~3 GiB each, at most 14 in parallel in a 60 GiB container. Each episode takes 1–2 h. Controlled by environment variables `SETTINGS` ("name lead delay replan" lines), `POL`, `OUT`, `LAG`, `SEEDS`, `EXTRA` and `PAR`.
- `scripts/eval_policy_fragile.py` new options:
  - `--arm-lag`: arm command delay, s;
  - `--lead`: overrides `omakase.tracker.TAU`;
  - `--infer-delay` and `--replan`: the `AsyncChunks` background-inference emulation;
  - `--real-inputs`: pad 0, width 25 mm.
- `omakase/balls.py`: `step()` honours `act_delay`. The default is 0, so nothing changes for old runs.
- `scripts/gen_demos_balls.py --arm-lag`: Oracle demos with the arm lag. The teacher aims `0.04 + lag` s ahead. 200/200 demos succeeded, taking ~13 h on 14 workers.
- `scripts/run_lag_finetune.sh`: lagged demos, then a 20k-step fine-tune from D's 60k checkpoint, then eval.
- `scripts/make_realin_dataset.py` + `scripts/run_realin_finetune.sh`: copy a demo set with the real inputs (stats unchanged, videos symlinked), then fine-tune for 20k steps (~1.75 h on one A6000), then eval. Use `SRC=r3_082lag_D NAME=lagrealin` for the combined model.

## Files

- `summary.csv`: success per setting (folder, setting, on_plate, episodes, failure counts).
- `episodes.csv`: all 230 episodes, with an `on_plate` column.

Models (not in git) are in `outputs/diffusion_r3_082lag_D_ft`, `outputs/diffusion_r3_082_D_realin_ft` and `outputs/diffusion_r3_082_D_lagrealin_ft`.

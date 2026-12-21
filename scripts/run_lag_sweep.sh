#!/bin/bash
# Sim-to-real check for policy D (r3_082): real-arm style timing in the ball-sushi sim.
# arm lag 0.13 s (measured on the Cello) + background inference (chunk arrives DELAY s after its observation),
# tracking lead LEAD s, new inference every R control steps (30 Hz). 0.10 m/s, seeds 50000-50009,
# one process per episode. Reference: D with no lag / no delay / 8-step chunks = 6/10 on the plate.
#   PAR=20 bash scripts/run_lag_sweep.sh > results_r3_082_DF/lag_sweep.log 2>&1
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD:$PWD/scripts OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
POL=${POL:-outputs/diffusion_r3_082_D_s0/checkpoints/last/pretrained_model}
OUT=${OUT:-results_r3_082_DF/lag_sweep}
PAR=${PAR:-20}
LAG=${LAG:-0.13}
SEEDS=${SEEDS:-"$(seq 50000 50009)"}
EXTRA=${EXTRA:-}   # extra eval args, e.g. "--residual outputs/rl_residual_r3_082_D_s0/residual.pt" or "--real-inputs"
# name lead delay replan
SETTINGS=${SETTINGS:-"RT_L0.20_R8 0.20 0.27 8
RT_L0.13_R8 0.13 0.27 8
RT_L0.25_R8 0.25 0.27 8
RT_L0.20_R16 0.20 0.27 16
RT_L0.13_R16 0.13 0.27 16
RT_L0.20_R32 0.20 0.27 32
RT_L0.13_R32 0.13 0.27 32
FAST_L0.13_R4 0.13 0.13 4"}
mkdir -p $OUT
echo "$SETTINGS" | while read name lead delay R; do
  for s in $SEEDS; do echo "$name $lead $delay $R $s"; done
done | xargs -P $PAR -L 1 bash -c '
  o='$OUT'/$0_s$4
  [ -f $o/episodes.csv ] && exit 0
  python scripts/eval_policy_fragile.py '$POL' --balls results_balls/fit_joint29/press_fit.json \
    --timestep 3.223454519070822e-05 --crush-set 1000 --name $0 --n 1 --seed $4 --t 0.5 --speed 0.1 \
    --ddim-steps 10 --videos 0 --device cpu --arm-lag '$LAG' --lead $1 --infer-delay $2 --replan $3 '"$EXTRA"' \
    --out $o > $o.log 2>&1 && echo "$(date +%T) done $0 s$4" || echo "$(date +%T) FAILED $0 s$4"'
echo "$(date) all done"

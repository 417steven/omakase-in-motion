#!/bin/bash
# Sim-to-real (2026-12-21): fine-tune policy D (r3_082) on demos recorded with the real arm's 0.13 s lag.
# 1. Oracle demos with --arm-lag (teacher aims 0.13 s further ahead), CPU workers
# 2. fine-tune D from its 60k checkpoint on those demos (GPU)
# 3. eval with real-arm timing (arm lag 0.13 s, inference 0.27 s, new inference every 8 steps), 0.10 m/s,
#    seeds 50000-50009, through run_lag_sweep.sh. Re-running skips finished stages.
#   GPU=<free card> nohup bash scripts/run_lag_finetune.sh > results_r3_082_DF/lag_finetune.log 2>&1 &
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD:$PWD/scripts CUDA_DEVICE_ORDER=PCI_BUS_ID
TAG=r3_082lag
MAT=results_balls/fit_joint29/press_fit.json
DT=3.223454519070822e-05
LAG=${LAG:-0.13}
N_DEMOS=${N_DEMOS:-200}; GEN_WORKERS=${GEN_WORKERS:-20}; STEPS=${STEPS:-20000}
BASE=outputs/diffusion_r3_082_D_s0/checkpoints/last/pretrained_model
FT=outputs/diffusion_${TAG}_D_ft

if [ ! -f data/${TAG}_DF.done ]; then
  echo "$(date) demos: oracle F=0.8 N v=10 mm/s, arm lag $LAG s, $N_DEMOS demos, $GEN_WORKERS workers"
  CUDA_VISIBLE_DEVICES="" python scripts/gen_demos_balls.py --mat $MAT --timestep $DT --teacher oracle --F 0.8 --v 0.010 \
    --crush-set 1000 --arm-lag $LAG --seed 1 --n $N_DEMOS --workers $GEN_WORKERS \
    --out-D data/${TAG}_D --out-F data/${TAG}_F > outputs/gen_${TAG}.log 2>&1 || { echo "$(date) demos FAILED"; exit 1; }
  tail -1 outputs/gen_${TAG}.log
  touch data/${TAG}_DF.done
fi

if [ ! -f $FT/checkpoints/$(printf %06d $STEPS)/pretrained_model/model.safetensors ]; then
  echo "$(date) fine-tune D from $BASE, $STEPS steps, GPU ${GPU:-0}"
  if [ -f $FT/checkpoints/last/pretrained_model/train_config.json ]; then
    CUDA_VISIBLE_DEVICES=${GPU:-0} lerobot-train --config_path=$FT/checkpoints/last/pretrained_model/train_config.json \
      --resume=true >> $FT.log 2>&1
  else
    rm -rf $FT
    CUDA_VISIBLE_DEVICES=${GPU:-0} lerobot-train --policy.path=$BASE --policy.push_to_hub=false --policy.device=cuda \
      --dataset.repo_id=local/${TAG}_D --dataset.root=data/${TAG}_D --dataset.image_transforms.enable=true \
      --seed=0 --output_dir=$FT --job_name=diffusion_${TAG}_D_ft --steps=$STEPS --batch_size=32 \
      --save_freq=10000 --num_workers=8 > $FT.log 2>&1
  fi
  [ -f $FT/checkpoints/$(printf %06d $STEPS)/pretrained_model/model.safetensors ] || { echo "$(date) fine-tune FAILED, see $FT.log"; exit 1; }
fi

echo "$(date) eval fine-tuned D with real-arm timing"
# lead 0.12 = what D was trained with (the lag is now in the demos); 0.20 = what the real arm uses
POL=$FT/checkpoints/last/pretrained_model OUT=results_r3_082_DF/lag_sweep_ft PAR=${PAR:-14} LAG=$LAG \
SETTINGS="FT_L0.12_R8 0.12 0.27 8
FT_L0.20_R8 0.20 0.27 8" bash scripts/run_lag_sweep.sh
echo "$(date) lag fine-tune pipeline done"

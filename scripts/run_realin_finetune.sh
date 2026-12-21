#!/bin/bash
# Sim-to-real (2026-12-21): fine-tune D (r3_082) with the real arm's inputs (pad compression 0, width 25 mm),
# on the existing 400 Oracle demos (no arm lag), then eval with real-arm inputs, with and without real timing.
#   GPU=<free card> bash scripts/run_realin_finetune.sh > results_r3_082_DF/realin_finetune.log 2>&1
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD:$PWD/scripts CUDA_DEVICE_ORDER=PCI_BUS_ID
STEPS=${STEPS:-20000}
SRC=${SRC:-r3_082_D}   # r3_082lag_D: the demos recorded with 0.13 s arm lag
DS=${SRC}_realin
NAME=${NAME:-realin}
BASE=outputs/diffusion_r3_082_D_s0/checkpoints/last/pretrained_model
FT=outputs/diffusion_r3_082_D_${NAME}_ft
[ -f data/$DS/meta/info.json ] || python scripts/make_realin_dataset.py data/$SRC data/$DS \
  || { echo "$(date) dataset FAILED"; exit 1; }
if [ ! -f $FT/checkpoints/$(printf %06d $STEPS)/pretrained_model/model.safetensors ]; then
  echo "$(date) fine-tune D (real-arm inputs) from $BASE, $STEPS steps, GPU ${GPU:-0}"
  if [ -f $FT/checkpoints/last/pretrained_model/train_config.json ]; then
    CUDA_VISIBLE_DEVICES=${GPU:-0} lerobot-train --config_path=$FT/checkpoints/last/pretrained_model/train_config.json \
      --resume=true >> $FT.log 2>&1
  else
    rm -rf $FT
    CUDA_VISIBLE_DEVICES=${GPU:-0} lerobot-train --policy.path=$BASE --policy.push_to_hub=false --policy.device=cuda \
      --dataset.repo_id=local/$DS --dataset.root=data/$DS --dataset.image_transforms.enable=true \
      --seed=0 --output_dir=$FT --job_name=diffusion_r3_082_D_${NAME}_ft --steps=$STEPS --batch_size=32 \
      --save_freq=10000 --num_workers=8 > $FT.log 2>&1
  fi
  [ -f $FT/checkpoints/$(printf %06d $STEPS)/pretrained_model/model.safetensors ] || { echo "$(date) fine-tune FAILED, see $FT.log"; exit 1; }
fi
echo "$(date) eval"
POL=$FT/checkpoints/last/pretrained_model OUT=results_r3_082_DF/lag_sweep_${NAME}_ft PAR=${PAR:-7} EXTRA=--real-inputs \
  SETTINGS="$(for L in ${LEADS:-0.20}; do echo "${NAME^^}_L${L}_R8 $L 0.27 8"; done)" bash scripts/run_lag_sweep.sh &
POL=$FT/checkpoints/last/pretrained_model OUT=results_r3_082_DF/lag_sweep_${NAME}_ft0 PAR=${PAR:-7} EXTRA=--real-inputs LAG=0 \
  SETTINGS="${NAME^^}_nolag_R8 0.12 0 8" bash scripts/run_lag_sweep.sh &
wait
echo "$(date) real-input fine-tune pipeline done"

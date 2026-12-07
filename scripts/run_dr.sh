#!/usr/bin/env bash
# Domain-randomization experiment.
#   data:  200 demos with visual + physics DR (level 1)
#   train: DP and ACT on it, plus LeRobot image augmentation (brightness/contrast/saturation/hue/sharpness)
#   eval:  {old models, DR models} x {nominal scene, DR scene level 1, unseen harder DR level 1.5}, 100 eps each
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=$PWD MUJOCO_GL=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
N_DEMOS=${N_DEMOS:-200}; STEPS=${STEPS:-40000}; N_EVAL=${N_EVAL:-100}
GPU_A=${GPU_A:-0}; GPU_B=${GPU_B:-1}
P=checkpoints/last/pretrained_model
mkdir -p outputs results_dr

# 1. data
[ -f data/sushi_A_dr/meta/info.json ] || \
  python scripts/gen_demos.py --n "$N_DEMOS" --variant A --seed 0 --dr 1 --out data/sushi_A_dr > outputs/gen_A_dr.log 2>&1

# 2. train
train() { # name policy gpu
  [ -d outputs/$1/checkpoints/last ] && return
  CUDA_VISIBLE_DEVICES=$3 lerobot-train --dataset.repo_id=local/sushi_A_dr --dataset.root=data/sushi_A_dr \
    --dataset.image_transforms.enable=true \
    --policy.type=$2 --policy.push_to_hub=false --policy.device=cuda \
    --output_dir=outputs/$1 --job_name=$1 --steps=$STEPS --batch_size=32 --save_freq=$STEPS \
    --num_workers=8 > outputs/$1.log 2>&1
}
train dp_A_dr diffusion $GPU_A &
train act_A_dr act $GPU_B &
wait

# 3. eval (grip cap 20 everywhere, as recommended for deployment)
ev() { # tag model gpu dr [extra...]
  local tag=$1 model=$2 gpu=$3 dr=$4; shift 4
  [ -f results_dr/$tag/summary.json ] && return
  CUDA_VISIBLE_DEVICES=$gpu python scripts/eval_policy.py outputs/$model/$P --n "$N_EVAL" --grip-cap 20 \
    --dr "$dr" --videos 2 --out results_dr/$tag "$@" > results_dr/$tag.log 2>&1
}
DP="--ddim-steps 10"; ACT="--temporal-ensemble 0.01"
ev dp_dr__scene0     dp_A_dr  $GPU_A 0   $DP &
ev dp_dr__scene1     dp_A_dr  $GPU_B 1   $DP &
ev dp_old__scene1    dp_A     $GPU_A 1   $DP &
ev act_dr__scene1    act_A_dr $GPU_B 1   $ACT &
wait
ev act_dr__scene0    act_A_dr $GPU_A 0   $ACT &
ev act_old__scene1   act_A    $GPU_B 1   $ACT &
ev dp_dr__scene1.5   dp_A_dr  $GPU_A 1.5 $DP &
ev dp_old__scene1.5  dp_A     $GPU_B 1.5 $DP &
wait
echo DONE

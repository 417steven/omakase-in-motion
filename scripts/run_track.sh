#!/usr/bin/env bash
# GEM-style decomposition experiment (variant T): tracker + relative actions.
# Same 200-demo DR setup as run_dr.sh, so results compare directly with dp_A_dr / act_A_dr.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=$PWD MUJOCO_GL=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
N_DEMOS=${N_DEMOS:-200}; STEPS=${STEPS:-40000}; N_EVAL=${N_EVAL:-100}
GPU_A=${GPU_A:-0}; GPU_B=${GPU_B:-1}
P=checkpoints/last/pretrained_model
mkdir -p outputs results_track

[ -f data/sushi_T_dr/meta/info.json ] || \
  python scripts/gen_demos.py --n "$N_DEMOS" --variant T --seed 0 --dr 1 --out data/sushi_T_dr > outputs/gen_T_dr.log 2>&1

train() { # name policy gpu
  [ -d outputs/$1/checkpoints/last ] && return
  CUDA_VISIBLE_DEVICES=$3 lerobot-train --dataset.repo_id=local/sushi_T_dr --dataset.root=data/sushi_T_dr \
    --dataset.image_transforms.enable=true \
    --policy.type=$2 --policy.push_to_hub=false --policy.device=cuda \
    --output_dir=outputs/$1 --job_name=$1 --steps=$STEPS --batch_size=32 --save_freq=$STEPS \
    --num_workers=8 > outputs/$1.log 2>&1
}
train dp_T_dr diffusion $GPU_A &
train act_T_dr act $GPU_B &
wait

ev() { # tag model gpu dr [extra...]
  local tag=$1 model=$2 gpu=$3 dr=$4; shift 4
  [ -f results_track/$tag/summary.json ] && return
  CUDA_VISIBLE_DEVICES=$gpu python scripts/eval_policy.py outputs/$model/$P --n "$N_EVAL" --grip-cap 20 \
    --decomposed --dr "$dr" --videos 2 --out results_track/$tag "$@" > results_track/$tag.log 2>&1
}
ev dpT__scene0  dp_T_dr  $GPU_A 0 --ddim-steps 10 &
ev dpT__scene1  dp_T_dr  $GPU_B 1 --ddim-steps 10 &
ev actT__scene0 act_T_dr $GPU_A 0 --temporal-ensemble 0.01 &
ev actT__scene1 act_T_dr $GPU_B 1 --temporal-ensemble 0.01 &
wait
echo DONE

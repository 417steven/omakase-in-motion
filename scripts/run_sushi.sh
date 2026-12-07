#!/usr/bin/env bash
# Full sushi-version experiment pipeline. Each step skips work that already exists.
#   N_DEMOS=100 STEPS=40000 bash scripts/run_sushi.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=$PWD MUJOCO_GL=egl CUDA_DEVICE_ORDER=PCI_BUS_ID   # match nvidia-smi numbering
N_DEMOS=${N_DEMOS:-100}
STEPS=${STEPS:-40000}
N_EVAL=${N_EVAL:-30}
# GPUs 2,3 are often busy with other jobs on this machine; two jobs per GPU is fine for ACT
GPU_A=${GPU_A:-0}; GPU_B=${GPU_B:-1}; GPU_C=${GPU_C:-0}; GPU_D=${GPU_D:-1}

gen() { [ -f data/sushi_$1/meta/info.json ] || python scripts/gen_demos.py --n "$N_DEMOS" --variant "$1" --seed 0 --out data/sushi_$1; }
train() { # name policy variant gpu [extra...]
  local name=$1 pol=$2 var=$3 gpu=$4; shift 4
  [ -d outputs/$name/checkpoints/last ] && return
  CUDA_VISIBLE_DEVICES=$gpu lerobot-train --dataset.repo_id=local/sushi_$var --dataset.root=data/sushi_$var \
    --policy.type=$pol --policy.push_to_hub=false --policy.device=cuda \
    --output_dir=outputs/$name --job_name=$name --steps=$STEPS --batch_size=32 --save_freq=$STEPS \
    --num_workers=8 "$@" > outputs/$name.log 2>&1
}
ev() { # name gpu tag [extra...]
  local name=$1 gpu=$2 tag=$3; shift 3
  CUDA_VISIBLE_DEVICES=$gpu python scripts/eval_policy.py outputs/$name/checkpoints/last/pretrained_model \
    --n "$N_EVAL" --out results/${name}_${tag} "$@" > results/${name}_${tag}.log 2>&1
}
mkdir -p outputs results

# 1. data (same seed -> same episodes in A/B/C)
gen A > outputs/gen_A.log 2>&1 & gen B > outputs/gen_B.log 2>&1 & gen C > outputs/gen_C.log 2>&1 & wait

# 2. train 4 models in parallel on 4 GPUs
train act_A act A $GPU_A &
train act_B act B $GPU_B &
train act_C act C $GPU_C &
train dp_A diffusion A $GPU_D &
wait

# 3. evaluate
ev act_A $GPU_A chunk100 &                                   # default: re-plans only after 3.3 s
ev act_A $GPU_B chunk10 --n-action-steps 10 &
ev act_A $GPU_C te --temporal-ensemble 0.01 &
ev dp_A  $GPU_D ddim10 --ddim-steps 10 &
wait
ev act_B $GPU_A te --temporal-ensemble 0.01 &
ev act_C $GPU_B te --temporal-ensemble 0.01 --with-effort &
ev act_A $GPU_C te_cap20 --temporal-ensemble 0.01 --grip-cap 20 &
ev act_A $GPU_D te_fast --temporal-ensemble 0.01 --speed fast &
wait

python scripts/summarize.py results

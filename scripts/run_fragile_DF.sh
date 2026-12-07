#!/usr/bin/env bash
# Plan W5 groups D (computed tracking) and F (learned tracking) on the fragile sushi.
# Same teacher (10 mm/s), same 200 episodes, same observation; only the action label differs.
# 3 training seeds each (plan W6), evaluated on the same test episodes as groups A / B / C.
#
#   VARIANTS="D" GPUS="0 1" bash scripts/run_fragile_DF.sh      # server4: group D only
#   VARIANTS="F" GPUS="0 1" bash scripts/run_fragile_DF.sh      # server5: group F only
#
# Jobs (variant x seed) run GPUS-at-a-time: one job per listed GPU, then the next batch.
# Demo generation runs first and alone (generation + training together hit the 60 GB RAM limit before).
# Eval cost: 5 tightness x 3 belt speeds x N_EVAL episodes per model, policy queried every step.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=$PWD:$PWD/scripts MUJOCO_GL=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
N_DEMOS=${N_DEMOS:-200}; STEPS=${STEPS:-40000}; N_EVAL=${N_EVAL:-50}
POLICY=${POLICY:-diffusion}            # plan: the team's Diffusion Policy; "act" also works
VARIANTS=${VARIANTS:-"D F"}
SEEDS=${SEEDS:-"0 1 2"}
GPUS=${GPUS:-"0 1"}
P=checkpoints/last/pretrained_model
mkdir -p outputs results_fragile_DF

for V in $VARIANTS; do                  # --seed 0 for every variant: D and F get the same episodes
  [ -f data/fragile_$V/meta/info.json ] || \
    python scripts/gen_demos_fragile.py --variant $V --n "$N_DEMOS" --seed 0 --out data/fragile_$V \
      > outputs/gen_fragile_$V.log 2>&1
done

train() { # variant seed gpu
  local name=${POLICY}_fragile_$1_s$2
  [ -d outputs/$name/checkpoints/last ] && return
  CUDA_VISIBLE_DEVICES=$3 lerobot-train --dataset.repo_id=local/fragile_$1 --dataset.root=data/fragile_$1 \
    --dataset.image_transforms.enable=true --seed=$2 \
    --policy.type=$POLICY --policy.push_to_hub=false --policy.device=cuda \
    --output_dir=outputs/$name --job_name=$name --steps=$STEPS --batch_size=32 --save_freq=$STEPS \
    --num_workers=4 > outputs/$name.log 2>&1
}
ev() { # variant seed gpu
  local name=${POLICY}_fragile_$1_s$2
  [ -f results_fragile_DF/$name/summary.json ] && return
  local extra="--ddim-steps 10 --n-action-steps 1"
  [ "$POLICY" = act ] && extra="--temporal-ensemble 0.01"
  CUDA_VISIBLE_DEVICES=$3 python scripts/eval_policy_fragile.py outputs/$name/$P --name $name --n "$N_EVAL" \
    $extra --out results_fragile_DF/$name > results_fragile_DF/$name.log 2>&1
}
run_all() { # fn
  local gpus=($GPUS) jobs=() i=0
  for V in $VARIANTS; do for S in $SEEDS; do jobs+=("$V $S"); done; done
  while [ $i -lt ${#jobs[@]} ]; do
    for g in "${gpus[@]}"; do
      [ $i -lt ${#jobs[@]} ] || break
      $1 ${jobs[$i]} $g &
      i=$((i + 1))
    done
    wait
  done
}
run_all train
run_all ev
echo DONE

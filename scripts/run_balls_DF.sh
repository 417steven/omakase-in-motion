#!/usr/bin/env bash
# Ball sushi, groups D (computed tracking) and F (learned tracking) - one-day version, server7 GPU 0 only.
#   1. demos: one rollout set written as both datasets (scripts/gen_demos_balls.py, parallel workers)
#   2. train D and F (Diffusion Policy) side by side on the one GPU
#   3. evaluate each model two ways, each belt speed in its own process:
#        own   the policy also decides how far to close the gripper
#        rule  the policy moves the arm, group C's force rule stops the gripper (ForceGuard)
#
#   nohup bash scripts/run_balls_DF.sh > results_balls_DF.log 2>&1 &
#   SEEDS="1 2" bash scripts/run_balls_DF.sh          # more training seeds afterwards (demos are reused)
set -euo pipefail
cd "$(dirname "$0")/.."
source "${VENV:-$HOME/omakase_fragile/.venv}/bin/activate"   # the NAS2 repo has no .venv; the venv lives in ~/omakase_fragile
export PYTHONPATH=$PWD:$PWD/scripts MUJOCO_GL=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${GPU:-0}          # GPUs 1-3 on server7 belong to other people
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
MAT=${MAT:-results_balls/press_fit.json}
TEACHER=${TEACHER:-force}; RULE_F=${RULE_F:-0.5}; RULE_V=${RULE_V:-0.010}
N_DEMOS=${N_DEMOS:-200}; GEN_WORKERS=${GEN_WORKERS:-10}
STEPS=${STEPS:-20000}; SEEDS=${SEEDS:-0}; N_EVAL=${N_EVAL:-50}
SPEEDS=${SPEEDS:-"0.05 0.1 0.15"}
POLICY=diffusion
OUT=results_balls_DF
P=checkpoints/last/pretrained_model
mkdir -p outputs $OUT

# data/balls_DF.done marks finished demos (meta/info.json is written when a dataset is CREATED, so a
# killed run would otherwise look complete)
if [ ! -f data/balls_DF.done ]; then
  echo "$(date) demos ($TEACHER, F=$RULE_F N, v=$RULE_V m/s, $N_DEMOS)"
  python scripts/gen_demos_balls.py --mat $MAT --teacher $TEACHER --F $RULE_F --v $RULE_V --n $N_DEMOS \
    --workers $GEN_WORKERS --out-D data/balls_D --out-F data/balls_F > outputs/gen_balls.log 2>&1
  tail -1 outputs/gen_balls.log
  touch data/balls_DF.done
fi

train() { # variant seed
  local name=${POLICY}_balls_$1_s$2
  [ -d outputs/$name/checkpoints/last ] && return
  lerobot-train --dataset.repo_id=local/balls_$1 --dataset.root=data/balls_$1 \
    --dataset.image_transforms.enable=true --seed=$2 \
    --policy.type=$POLICY --policy.push_to_hub=false --policy.device=cuda \
    --output_dir=outputs/$name --job_name=$name --steps=$STEPS --batch_size=32 --save_freq=$STEPS \
    --num_workers=8 > outputs/$name.log 2>&1
}

ev() { # variant seed mode speed
  local name=${POLICY}_balls_$1_s$2
  local out=$OUT/${name}_$3/v$4
  [ -f $out/summary.json ] && return
  mkdir -p $OUT/${name}_$3
  local extra="--ddim-steps 10 --n-action-steps 1"
  [ "$3" = rule ] && extra="$extra --grip-rule $RULE_F --grip-rule-v $RULE_V"
  python scripts/eval_policy_fragile.py outputs/$name/$P --balls $MAT --name ${name}_$3 --n "$N_EVAL" \
    --speed $4 $extra --videos 1 --out $out > $out.log 2>&1
}

echo "$(date) train seeds $SEEDS, $STEPS steps"
for S in $SEEDS; do for V in D F; do train $V $S & done; done
wait
echo "$(date) eval"
for S in $SEEDS; do for V in D F; do for M in own rule; do for SP in $SPEEDS; do
  ev $V $S $M $SP &
done; done; done; done
wait
echo "$(date) DONE"

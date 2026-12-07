#!/usr/bin/env bash
# Extra W6 run (added 2026-12-01): the trained D / F policies move the arm, but the gripper stops by
# group C's force rule (omakase.grasp.ForceGuard: free to camera width + 2 mm, then <= RULE_V, hold
# once the camera-read pad force reaches RULE_F). D and F then differ only in the tracking.
# Why: with the policy's own gripper, D / F crushed or pushed every sushi (the Teacher's stop point
# depends on the true break threshold, which the policy cannot see).
#
#   VARIANTS="D" GPUS="3 3 1" bash scripts/run_fragile_DF_rule.sh     # server4
#   VARIANTS="F" GPUS="0 1 2" bash scripts/run_fragile_DF_rule.sh     # server5
#
# One job per (variant, seed), all started at once; job i uses the i-th GPU in GPUS (round robin).
# A job whose model is still training waits for outputs/<name>/checkpoints/last, then evaluates.
# Same test episodes as every other group; results in results_fragile_DF_rule/<name>/.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=$PWD:$PWD/scripts MUJOCO_GL=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
POLICY=${POLICY:-diffusion}
VARIANTS=${VARIANTS:-"D F"}
SEEDS=${SEEDS:-"0 1 2"}
GPUS=${GPUS:-"0"}
N_EVAL=${N_EVAL:-50}
RULE_F=${RULE_F:-0.5}                  # N, group C's best setting at 10 mm/s
RULE_V=${RULE_V:-0.010}                # m/s, same closing speed as the Teacher and group C
OUT=results_fragile_DF_rule
P=checkpoints/last/pretrained_model
mkdir -p $OUT

one() { # variant seed gpu
  local name=${POLICY}_fragile_$1_s$2
  [ -f $OUT/$name/summary.json ] && return
  if [ ! -d outputs/$name/checkpoints/last ]; then
    echo "$name: waiting for training to finish"
    until [ -d outputs/$name/checkpoints/last ]; do sleep 300; done
    sleep 120                          # let the checkpoint finish writing
  fi
  local extra="--ddim-steps 10 --n-action-steps 1"
  [ "$POLICY" = act ] && extra="--temporal-ensemble 0.01"
  echo "$name: eval on GPU $3"
  CUDA_VISIBLE_DEVICES=$3 python scripts/eval_policy_fragile.py outputs/$name/$P --name ${name}_rule \
    --n "$N_EVAL" $extra --grip-rule "$RULE_F" --grip-rule-v "$RULE_V" --out $OUT/$name > $OUT/$name.log 2>&1
  echo "$name: done"
}

gpus=($GPUS); i=0
for V in $VARIANTS; do
  for S in $SEEDS; do
    one $V $S ${gpus[$((i % ${#gpus[@]}))]} &
    i=$((i + 1))
  done
done
wait
echo DONE

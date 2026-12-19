#!/usr/bin/env bash
# Ball sushi, D / F learn from the privileged Oracle teacher (2026-12-08), server7 GPU 0 only.
# Differences from run_balls_DF.sh (which learned from group C's force rule):
#   - demonstrator = Oracle (true pad force F, perfect tracking, no aim error); the saved
#     observations / D labels still come from the noisy tracker the student has at test time
#   - no-tear material at dt 1/9600 (the 1/4800 run broke bonds during the reset settle)
#   - more demos and steps (the 20k-step run had still-falling loss)
#   - eval executes action chunks (n_action_steps 8) instead of re-planning every step: with
#     1 step the gripper command jittered 1-2 units (= 0.5-1 mm) and the grip let go at lift
#   - only the "own" mode (the policy closes the gripper itself)
#   - group E: PPO fine-tunes a small residual on top of the trained D (scripts/rl_residual_D.py,
#     CPU workers, runs while D / F are being evaluated on the GPU), then is tested like D
#
#   nohup bash scripts/run_oracle_DF.sh > results_oracle_DF.log 2>&1 &
#
# Rerun with the r3_082 material (fit_joint29, 2026-12-17): only falling into pieces counts as
# 夾散 (that sushi keeps any dent, so a 3 mm set rule failed every grip), 10 eval episodes per speed:
#   TAG=r3_082 OUT=results_r3_082_DF MAT=results_balls/fit_joint29/press_fit.json \
#   DT=3.223454519070822e-05 CRUSH_SET=1000 N_EVAL=10 EVAL_T=0.5 GPU=<free card> \
#   nohup bash scripts/run_oracle_DF.sh > results_r3_082_DF.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
source "${VENV:-$HOME/omakase_fragile/.venv}/bin/activate"
export PYTHONPATH=$PWD:$PWD/scripts MUJOCO_GL=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${GPU:-0}          # GPUs 1-3 on server7 belong to other people
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
MAT=${MAT:-results_balls/press_fit_notear.json}
DT=${DT:-0.00010416666666666667}
ORACLE_F=${ORACLE_F:-0.8}; ORACLE_V=${ORACLE_V:-0.010}
N_DEMOS=${N_DEMOS:-400}; GEN_WORKERS=${GEN_WORKERS:-20}
STEPS=${STEPS:-60000}; SEEDS=${SEEDS:-0}; N_EVAL=${N_EVAL:-30}
SPEEDS=${SPEEDS:-"0.05 0.1 0.15"}
TAG=${TAG:-oracle}                      # names data/${TAG}_D, outputs/${POLICY}_${TAG}_D_s0, ...
CRUSH_SET=${CRUSH_SET:-3}               # mm, env 夾散 rule (1000 = only falling into pieces)
# eval tightness values; the ball sushi ignores t (its stiffness / mass / width come from the material),
# so EVAL_T=0.5 runs N_EVAL episodes per speed instead of 5 near-identical copies of them
EVAL_T=${EVAL_T:-"0.1 0.3 0.5 0.7 0.9"}
# action steps executed per inference; read when each eval / RL starts, so it can still be changed
# (echo 1 > outputs/oracle_nact) while the demos / training run
nact() { cat outputs/oracle_nact 2>/dev/null || echo ${NACT:-8}; }
RL_ITERS=${RL_ITERS:-60}; RL_WORKERS=${RL_WORKERS:-24}
# like nact: outputs/${TAG}_rl_iters, when present, overrides RL_ITERS when E starts
rl_iters() { cat outputs/${TAG}_rl_iters 2>/dev/null || echo $RL_ITERS; }
POLICY=diffusion
OUT=${OUT:-results_oracle_DF}
P=checkpoints/last/pretrained_model
mkdir -p outputs $OUT

if [ ! -f data/${TAG}_DF.done ]; then
  echo "$(date) demos (oracle, F=$ORACLE_F N, v=$ORACLE_V m/s, $N_DEMOS, dt=$DT)"
  python scripts/gen_demos_balls.py --mat $MAT --timestep $DT --teacher oracle --F $ORACLE_F --v $ORACLE_V \
    --crush-set $CRUSH_SET --n $N_DEMOS --workers $GEN_WORKERS --out-D data/${TAG}_D --out-F data/${TAG}_F \
    > outputs/gen_${TAG}.log 2>&1
  tail -1 outputs/gen_${TAG}.log
  touch data/${TAG}_DF.done
fi

# Checkpoint every SAVE_FREQ steps and resume from checkpoints/last when re-run, so a killed
# run (the server containers were all restarted at 21:07 on 2026-12-08) loses at most SAVE_FREQ steps.
SAVE_FREQ=${SAVE_FREQ:-10000}
train() { # variant seed
  local name=${POLICY}_${TAG}_$1_s$2
  local d=outputs/$name final=outputs/$name/checkpoints/$(printf %06d $STEPS)
  [ -f $final/pretrained_model/model.safetensors ] && return
  if [ -f $d/checkpoints/last/pretrained_model/train_config.json ]; then
    echo "$(date) resume $name from $(readlink $d/checkpoints/last || echo last)"
    lerobot-train --config_path=$d/checkpoints/last/pretrained_model/train_config.json --resume=true \
      >> $d.log 2>&1
  else
    rm -rf $d    # killed before its first checkpoint: start clean (lerobot refuses an existing dir)
    lerobot-train --dataset.repo_id=local/${TAG}_$1 --dataset.root=data/${TAG}_$1 \
      --dataset.image_transforms.enable=true --seed=$2 \
      --policy.type=$POLICY --policy.push_to_hub=false --policy.device=cuda \
      --output_dir=$d --job_name=$name --steps=$STEPS --batch_size=32 --save_freq=$SAVE_FREQ \
      --num_workers=8 > $d.log 2>&1
  fi
  # keep only the final checkpoint (each one is ~3.3 GB with the optimizer state)
  [ -f $final/pretrained_model/model.safetensors ] && \
    find $d/checkpoints -mindepth 1 -maxdepth 1 -name '[0-9]*' ! -name $(basename $final) -exec rm -rf {} +
  return 0
}

ev() { # variant seed speed
  local name=${POLICY}_${TAG}_$1_s$2
  local out=$OUT/${name}_own/v$3
  [ -f $out/summary.json ] && return
  mkdir -p $OUT/${name}_own
  python scripts/eval_policy_fragile.py outputs/$name/$P --balls $MAT --timestep $DT --crush-set $CRUSH_SET --name ${name}_own \
    --n "$N_EVAL" --t $EVAL_T --speed $3 --ddim-steps 10 --n-action-steps $(nact) --videos 1 --out $out > $out.log 2>&1
}

echo "$(date) train seeds $SEEDS, $STEPS steps"
for S in $SEEDS; do for V in D F; do train $V $S & done; done
wait
echo "$(date) eval D / F (GPU) + RL fine-tuning of D = E (CPU)"
for S in $SEEDS; do for V in D F; do for SP in $SPEEDS; do ev $V $S $SP & done; done; done
for S in $SEEDS; do
  rl=outputs/rl_residual_${TAG}_D_s$S; it=$(rl_iters)
  [ -f $rl/residual_it$(printf %03d $it).pt ] || CUDA_VISIBLE_DEVICES="" python scripts/rl_residual_D.py     outputs/${POLICY}_${TAG}_D_s$S/$P --mat $MAT --timestep $DT --crush-set $CRUSH_SET --n-action-steps $(nact)     --workers $RL_WORKERS --iters $it --seed $S --out $rl > $rl.log 2>&1 || echo "$(date) RL s$S FAILED, see $rl.log"
done
wait
echo "$(date) eval E"
evE() { # seed speed
  local out=$OUT/rl_residual_${TAG}_D_s$1/v$2
  [ -f $out/summary.json ] && return
  mkdir -p $OUT/rl_residual_${TAG}_D_s$1
  python scripts/eval_policy_fragile.py outputs/${POLICY}_${TAG}_D_s$1/$P --balls $MAT --timestep $DT --crush-set $CRUSH_SET     --residual outputs/rl_residual_${TAG}_D_s$1/residual.pt --name E_s$1     --n "$N_EVAL" --t $EVAL_T --speed $2 --ddim-steps 10 --n-action-steps $(nact) --videos 1 --out $out > $out.log 2>&1
}
for S in $SEEDS; do for SP in $SPEEDS; do evE $S $SP & done; done
wait
echo "$(date) DONE"

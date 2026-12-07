#!/usr/bin/env bash
# Domain randomization v2 + 10,000 demos (straight belt, variant T).
#   per-episode DR level ~ U(0, 2) (0 = clean scene, 2 = twice the v2 ranges; physics capped at 1.25)
#   generation runs now on CPU; training waits until the 3000-demo run (run_big.sh) has freed the GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=$PWD MUJOCO_GL=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
WORKERS=${WORKERS:-20}; PER=${PER:-500}; STEPS=${STEPS:-100000}; N_EVAL=${N_EVAL:-100}
GPU_A=${GPU_A:-0}; GPU_B=${GPU_B:-1}
P=checkpoints/last/pretrained_model
mkdir -p outputs results_v2 data/shards_v2

for i in $(seq 0 $((WORKERS-1))); do
  [ -f data/shards_v2/V_$i/meta/info.json ] || \
    python scripts/gen_demos.py --n "$PER" --variant T --seed $((2000+i)) --dr-v2 --dr-range 0 2 \
      --out data/shards_v2/V_$i > outputs/gen_v2_$i.log 2>&1 &
done
wait

python - <<EOF
from pathlib import Path
from lerobot.datasets.aggregate import aggregate_datasets
out = Path("data/straight_T_v2_10k")
if not (out / "meta/info.json").exists():
    ids = range($WORKERS)
    aggregate_datasets(repo_ids=[f"local/V_{i}" for i in ids], roots=[Path(f"data/shards_v2/V_{i}") for i in ids],
                       aggr_repo_id="local/straight_T_v2_10k", aggr_root=out)
    print("merged", out)
EOF

# wait for the 3000-demo experiment to release the GPUs
while pgrep -u "$USER" -f "[r]un_big.sh" >/dev/null; do sleep 120; done

train() { # name policy gpu
  [ -d outputs/$1/checkpoints/last ] && return
  CUDA_VISIBLE_DEVICES=$3 lerobot-train --dataset.repo_id=local/straight_T_v2_10k --dataset.root=data/straight_T_v2_10k \
    --dataset.image_transforms.enable=true \
    --policy.type=$2 --policy.push_to_hub=false --policy.device=cuda \
    --output_dir=outputs/$1 --job_name=$1 --steps=$STEPS --batch_size=32 --save_freq=$STEPS \
    --num_workers=8 > outputs/$1.log 2>&1
}
train dp_v2_10k diffusion $GPU_A &
train act_v2_10k act $GPU_B &
wait

ev() { # tag model gpu level [extra...]
  local tag=$1 model=$2 gpu=$3 lv=$4; shift 4
  [ -f results_v2/$tag/summary.json ] && return
  local drflag="--dr $lv --dr-v2"; [ "$lv" = "0" ] && drflag="--dr 0"
  CUDA_VISIBLE_DEVICES=$gpu python scripts/eval_policy.py outputs/$model/$P --n "$N_EVAL" --grip-cap 20 \
    --decomposed $drflag --videos 2 --out results_v2/$tag "$@" > results_v2/$tag.log 2>&1
}
DP="--ddim-steps 10"; ACT="--temporal-ensemble 0.01"
ev dpv2__L0     dp_v2_10k        $GPU_A 0 $DP &
ev dpv2__v2L1   dp_v2_10k        $GPU_B 1 $DP &
ev dpv2__v2L2   dp_v2_10k        $GPU_A 2 $DP &
ev actv2__v2L1  act_v2_10k       $GPU_B 1 $ACT &
wait
ev actv2__L0    act_v2_10k       $GPU_A 0 $ACT &
ev actv2__v2L2  act_v2_10k       $GPU_B 2 $ACT &
ev dp3000__v2L1 dp_straight3000  $GPU_A 1 $DP &      # old (v1, 3000 demos) model in the v2 world
ev dp3000__v2L2 dp_straight3000  $GPU_B 2 $DP &
wait
echo DONE

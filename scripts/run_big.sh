#!/usr/bin/env bash
# Straight 70 x 10 cm belt + large dataset (variant T = GEM-style decomposition, DR level 1).
#   24 parallel generators x 125 demos = 3000 demos, merged into data/straight_T_dr3000.
#   The first 2 shards (250 demos) also form data/straight_T_dr250 to measure the effect of data size.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=$PWD MUJOCO_GL=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
WORKERS=${WORKERS:-24}; PER=${PER:-125}; STEPS=${STEPS:-100000}; N_EVAL=${N_EVAL:-100}
GPU_A=${GPU_A:-0}; GPU_B=${GPU_B:-1}; GPU_C=${GPU_C:-3}
P=checkpoints/last/pretrained_model
mkdir -p outputs results_big data/shards

# 1. generate shards in parallel (different seeds -> different episodes)
for i in $(seq 0 $((WORKERS-1))); do
  [ -f data/shards/T_$i/meta/info.json ] || \
    python scripts/gen_demos.py --n "$PER" --variant T --seed $((1000+i)) --dr 1 --out data/shards/T_$i \
      > outputs/gen_shard_$i.log 2>&1 &
done
wait

# 2. merge
python - <<EOF
from pathlib import Path
from lerobot.datasets.aggregate import aggregate_datasets
def merge(ids, out):
    if Path(out, "meta/info.json").exists(): return
    aggregate_datasets(repo_ids=[f"local/T_{i}" for i in ids], roots=[Path(f"data/shards/T_{i}") for i in ids],
                       aggr_repo_id=f"local/{Path(out).name}", aggr_root=Path(out))
    print("merged", out)
merge(range($WORKERS), "data/straight_T_dr3000")
merge(range(2), "data/straight_T_dr250")
EOF

# 3. train: DP + ACT on 3000 demos, DP on 250 demos (data-size baseline)
train() { # name policy data gpu
  [ -d outputs/$1/checkpoints/last ] && return
  CUDA_VISIBLE_DEVICES=$4 lerobot-train --dataset.repo_id=local/$3 --dataset.root=data/$3 \
    --dataset.image_transforms.enable=true \
    --policy.type=$2 --policy.push_to_hub=false --policy.device=cuda \
    --output_dir=outputs/$1 --job_name=$1 --steps=$STEPS --batch_size=32 --save_freq=$STEPS \
    --num_workers=8 > outputs/$1.log 2>&1
}
train dp_straight3000  diffusion straight_T_dr3000 $GPU_A &
train act_straight3000 act       straight_T_dr3000 $GPU_B &
train dp_straight250   diffusion straight_T_dr250  $GPU_C &
wait

# 4. evaluate (decomposed controller, grip cap 20), nominal scene and DR scene
ev() { # tag model gpu dr [extra...]
  local tag=$1 model=$2 gpu=$3 dr=$4; shift 4
  [ -f results_big/$tag/summary.json ] && return
  CUDA_VISIBLE_DEVICES=$gpu python scripts/eval_policy.py outputs/$model/$P --n "$N_EVAL" --grip-cap 20 \
    --decomposed --dr "$dr" --videos 2 --out results_big/$tag "$@" > results_big/$tag.log 2>&1
}
DP="--ddim-steps 10"; ACT="--temporal-ensemble 0.01"
ev dp3000__scene0  dp_straight3000  $GPU_A 0 $DP &
ev dp3000__scene1  dp_straight3000  $GPU_B 1 $DP &
ev act3000__scene0 act_straight3000 $GPU_C 0 $ACT &
ev act3000__scene1 act_straight3000 $GPU_A 1 $ACT &
ev dp250__scene0   dp_straight250   $GPU_B 0 $DP &
ev dp250__scene1   dp_straight250   $GPU_C 1 $DP &
wait
echo DONE

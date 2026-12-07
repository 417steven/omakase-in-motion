#!/usr/bin/env bash
# Stage 2 (after the v2 10k generation): train + evaluate everything, sized for this machine's
# 60 GB memory cgroup (three trainings were OOM-killed when generation and training overlapped).
#   GPU 0: DP  v2 10k      GPU 1: ACT v2 10k   (num_workers=4 each)
#   The v1 3000-demo models (dp_straight3000 / act_straight3000) are trained on server5 and the
#   250-demo baseline on server4 (Inference sessions), writing to the NAS copy of this project;
#   their v2-world evals below run only once those checkpoints show up here.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=$PWD MUJOCO_GL=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
STEPS=${STEPS:-100000}; N_EVAL=${N_EVAL:-100}; NW=${NW:-4}
P=checkpoints/last/pretrained_model
mkdir -p results_big results_v2

# 1. wait for the 20 v2 generators, then merge
while pgrep -u "$USER" -f "[g]en_demos.py --n 500" >/dev/null; do sleep 60; done
# server4 produced shards V_20..V_29 (5000 demos) on the NAS: copy them next to ours
for i in $(seq 20 29); do
  [ -d data/shards_v2/V_$i ] || cp -r /home/nas2/Workspace/Steven/omakase_sim/data/shards_v2/V_$i data/shards_v2/
done
python - <<'EOF'
from pathlib import Path
from lerobot.datasets.aggregate import aggregate_datasets
out = Path("data/straight_T_v2_15k")
if not (out / "meta/info.json").exists():
    ids = [i for i in range(30) if Path(f"data/shards_v2/V_{i}/meta/info.json").exists()]
    aggregate_datasets(repo_ids=[f"local/V_{i}" for i in ids], roots=[Path(f"data/shards_v2/V_{i}") for i in ids],
                       aggr_repo_id="local/straight_T_v2_15k", aggr_root=out)
    print("merged", out, len(ids), "shards")
EOF

# 2. train four models at once
train() { # name policy data gpu
  [ -d outputs/$1/checkpoints/last ] && return
  CUDA_VISIBLE_DEVICES=$4 lerobot-train --dataset.repo_id=local/$3 --dataset.root=data/$3 \
    --dataset.image_transforms.enable=true \
    --policy.type=$2 --policy.push_to_hub=false --policy.device=cuda \
    --output_dir=outputs/$1 --job_name=$1 --steps=$STEPS --batch_size=32 --save_freq=$STEPS \
    --num_workers=$NW > outputs/$1.log 2>&1
}
train dp_v2_15k        diffusion straight_T_v2_15k 0 &
train act_v2_15k       act       straight_T_v2_15k 1 &
wait

# 3. evaluate (decomposed controller, grip cap 20); 4 at a time
ev() { # outdir tag model gpu drargs extra...
  local od=$1 tag=$2 model=$3 gpu=$4 dra=$5; shift 5
  [ -f $od/$tag/summary.json ] && return
  [ -d outputs/$model/$P ] || { echo "skip $tag: no checkpoint"; return; }
  CUDA_VISIBLE_DEVICES=$gpu python scripts/eval_policy.py outputs/$model/$P --n "$N_EVAL" --grip-cap 20 \
    --decomposed $dra --videos 2 --out $od/$tag "$@" > $od/$tag.log 2>&1
}
DP="--ddim-steps 10"; ACT="--temporal-ensemble 0.01"
ev results_v2  dpv2x15__L0       dp_v2_15k        0 "--dr 0"         $DP &
ev results_v2  dpv2x15__v2L1     dp_v2_15k        1 "--dr 1 --dr-v2" $DP &
ev results_v2  dpv2x15__v2L2     dp_v2_15k        0 "--dr 2 --dr-v2" $DP &
wait
ev results_v2  actv2x15__L0      act_v2_15k       0 "--dr 0"         $ACT &
ev results_v2  actv2x15__v2L1    act_v2_15k       1 "--dr 1 --dr-v2" $ACT &
ev results_v2  actv2x15__v2L2    act_v2_15k       0 "--dr 2 --dr-v2" $ACT &
wait
# old v1/3000 model in the v2 world (checkpoint trained on server5, copied back from the NAS)
N=/home/nas2/Workspace/Steven/omakase_sim/outputs/dp_straight3000
[ -d outputs/dp_straight3000 ] || { [ -d $N/$P ] && cp -r $N outputs/; }
ev results_v2  dp3000__v2L1   dp_straight3000  0 "--dr 1 --dr-v2" $DP &
ev results_v2  dp3000__v2L2   dp_straight3000  1 "--dr 2 --dr-v2" $DP &
wait
echo DONE

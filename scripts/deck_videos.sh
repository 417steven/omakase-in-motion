#!/usr/bin/env bash
# Clips of all seven ball-sushi groups on ONE episode (seed 50008, belt 0.15 m/s), for the
# 2026-12-09 slides. In the 90-episode evals this episode was: A dropped, B dropped, C OK,
# oracle OK, D dropped, F dropped, E OK. Each clip is re-run here, so its own result is what the
# label shows (the policies sample noise, so D / F / E may differ from the eval row).
#
#   bash scripts/deck_videos.sh            (server7, ~10 min, GPU 0 for D / F / E)
set -euo pipefail
cd "$(dirname "$0")/.."
source "${VENV:-$HOME/omakase_fragile/.venv}/bin/activate"
export PYTHONPATH=$PWD:$PWD/scripts MUJOCO_GL=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=4
SEED=${SEED:-50008}; SPEED=${SPEED:-0.15}
MAT=results_balls/press_fit_notear.json; DT=0.00010416666666666667
O=results_balls/videos_deck; mkdir -p $O
P=checkpoints/last/pretrained_model

rule() { # key group setting F v
  python scripts/deck_videos.py rule --group $2 --setting "$3" --F $4 --v $5 --seed $SEED --speed $SPEED \
    --out $O/raw_$1.mp4 > $O/raw_$1.log 2>&1
}
pol() { # key policy-dir [residual]
  local d=$O/eval_$1; rm -rf $d
  python scripts/eval_policy_fragile.py outputs/$2/$P --balls $MAT --timestep $DT --name deck_$1 \
    ${3:+--residual $3} --n 1 --seed $SEED --speed $SPEED --ddim-steps 10 --n-action-steps 8 --videos 1 \
    --out $d > $d.log 2>&1
  cp $d/ep000_t0.5_v$SPEED.mp4 $O/raw_$1.mp4
  python - $d/episodes.csv > $O/raw_$1.json <<'EOF'
import csv, json, sys
r = next(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
print(json.dumps(dict(fail_deform=r.get("fail_deform") or "OK", perm_set_mm=float(r["perm_set_mm"]),
                      peak_force_N=float(r["peak_force_N"]))))
EOF
}

rule A A "w=20mm" 0.5 10 &
rule B B "w=20mm" 0.5 10 &
rule C C "F=0.5N,v=10mm/s" 0.5 10 &
rule O oracle "oracle F=0.8N,v=10mm/s" 0.8 10 &
pol D diffusion_oracle_D_s0 &
pol F diffusion_oracle_F_s0 &
pol E diffusion_oracle_D_s0 outputs/rl_residual_oracle_D_s0/residual.pt &
wait

declare -A TITLE=([A]="A 組　固定開口 20 mm（硬指尖）" [B]="B 組　固定開口 20 mm（軟墊）" [C]="C 組　力的規則 0.5 N"
                  [O]="老師　真實夾力 0.8 N" [D]="D 組　模仿老師（追蹤用算的）" [F]="F 組　模仿老師（追蹤用學的）"
                  [E]="E 組　D ＋ 強化學習修正")
for k in A B C O D F E; do
  res=$(python -c "import json;print(json.load(open('$O/raw_$k.json'))['fail_deform'])")
  note=$(python -c "import json;j=json.load(open('$O/raw_$k.json'));print(f\"永久變形 {j['perm_set_mm']:.1f} mm\")")
  python scripts/deck_videos.py label --raw $O/raw_$k.mp4 --result "$res" --note "$note" \
    --title "${TITLE[$k]}" --sub "同一顆壽司 · 輸送帶 $SPEED m/s" --out $O/$k.mp4
  echo "$k $res $note"
done | tee $O/results.txt
# press-test clip: poster = its first frame (the last frame is press_video.png)
python - <<'EOF'
import imageio
from PIL import Image
r = imageio.get_reader("results_balls/n54_dt9600/press_video.mp4")
Image.fromarray(r.get_data(0)).save("results_balls/videos_deck/press_first.png")
print("press", r.get_meta_data().get("duration"), r.get_meta_data().get("size"))
EOF
echo DONE

#!/bin/bash
# GPU press fitter check on server7 (2026-12-09): 1168-ball nigiri lattice, nominal material.
# cpu = reference (1 core, background); gpu nworld 1 = correctness; gpu nworld 64/256 = speed + memory.
# usage: GPU=0 bash scripts/gpufit_check.sh   (VENV defaults to ~/omakase_fragile/.venv)
cd /home/nas2/Workspace/Steven/omakase_fragile
VENV=${VENV:-$HOME/omakase_fragile/.venv}
PY=$VENV/bin/python
export PYTHONPATH=. CUDA_VISIBLE_DEVICES=${GPU:-0}
NG="2.5 4 20 3 1 0 1.2 0 3.0 3.0 3.5 3.75"
O=results_balls/gpufit
mkdir -p $O
( t=$(date +%s); $PY scripts/gpu_press_fit.py --backend cpu --nigiri $NG --out $O/check_cpu > $O/check_cpu.log 2>&1
  echo "$(date) cpu exit $? $(( $(date +%s)-t ))s" >> $O/check.log ) &
for NW in 1 64 256; do
  t=$(date +%s)
  $PY scripts/gpu_press_fit.py --backend gpu --nworld $NW --nigiri $NG --out $O/check_gpu$NW > $O/check_gpu$NW.log 2>&1
  echo "$(date) gpu nworld $NW exit $? $(( $(date +%s)-t ))s" >> $O/check.log
done
wait
echo "$(date) all done" >> $O/check.log

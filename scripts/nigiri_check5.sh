#!/usr/bin/env bash
# Fifth nigiri check (2026-12-09): side slabs given by the user - 3.75 3.5 3.0 3.0 | 2.5 mm (band
# 25.1 mm) | 3.0 3.0 3.5 3.75 mm; 1168 balls, unbonded balls collide, no hard core, dt 1/19200
# (stable for the even lattice in nigiri_check3). Press + width and a press video. CPU only.
#   bash scripts/nigiri_check5.sh > results_balls/nigiri_check5.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/.."
source "${VENV:-$HOME/omakase_fragile/.venv}/bin/activate"
export PYTHONPATH=$PWD:$PWD/scripts OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MAT=results_balls/press_fit_notear.json
O=results_balls/nigiri_check5
DT=0.00005208333333333333
NG="2.5 4 20 3 1 0 1.2 0 3.0 3.0 3.5 3.75"
mkdir -p $O/press
( t0=$(date +%s); python -u scripts/press_balls.py --mat $MAT --show --width-test --timestep $DT --out $O/press --nigiri $NG > $O/press/log.txt 2>&1
  echo "$(date) press exit $? $(( $(date +%s) - t0 ))s" ) &
( t0=$(date +%s); MUJOCO_GL=egl python -u scripts/press_video.py render --nigiri $NG --timestep $DT \
      --mat $MAT --out $O/video/press_video > $O/video.log 2>&1
  echo "$(date) video exit $? $(( $(date +%s) - t0 ))s" ) &
wait
echo "$(date) all done"

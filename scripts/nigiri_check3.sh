#!/usr/bin/env bash
# Third nigiri check (2026-12-09): even ball sizes - 2.5 mm in the middle (band 22.6 mm), then
# 3.0 / 3.5 / 4.0 / 4.0 mm towards each end; 1054 balls, unbonded balls collide. Press + width with
# and without the hard core, and a press video (hard core 0.3). CPU only (video via EGL llvmpipe).
#   bash scripts/nigiri_check3.sh > results_balls/nigiri_check3.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/.."
source "${VENV:-$HOME/omakase_fragile/.venv}/bin/activate"
export PYTHONPATH=$PWD:$PWD/scripts OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MAT=results_balls/press_fit_notear.json
O=results_balls/nigiri_check3
DT=0.00005208333333333333
mkdir -p $O
run() { local name=$1; shift; mkdir -p $O/$name
  ( t0=$(date +%s); python -u scripts/press_balls.py --mat $MAT --show --width-test --timestep $DT --out $O/$name "$@" > $O/$name/log.txt 2>&1
    echo "$(date) $name exit $? $(( $(date +%s) - t0 ))s" ) & }
run even_core0  --nigiri 2.5 4 20 3 1 0   1.2 0.5
run even_core03 --nigiri 2.5 4 20 3 1 0.3 1.2 0.5
( t0=$(date +%s); MUJOCO_GL=egl python -u scripts/press_video.py render --nigiri 2.5 4 20 3 1 0.3 1.2 0.5 --timestep $DT \
      --mat $MAT --out $O/video_even_core03/press_video > $O/video_even_core03.log 2>&1
  echo "$(date) video_even_core03 exit $? $(( $(date +%s) - t0 ))s" ) &
wait
echo "$(date) all done"

#!/usr/bin/env bash
# Seventh nigiri check (2026-12-09): loaf shape D (q 3, plan p 4), the whole box grid deformed onto it
# (no ball moved on its own), slabs 3.75 3.5 3.0 3.0 | 2.5 | 3.0 3.0 3.5 3.75 mm; 1438 balls, collide, dt 1/19200
# (check6, outer balls moved onto the surface, caved in at 9.5 mm). Press + width and a press video. CPU only.
#   bash scripts/nigiri_check7.sh > results_balls/nigiri_check7.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/.."
source "${VENV:-$HOME/omakase_fragile/.venv}/bin/activate"
export PYTHONPATH=$PWD:$PWD/scripts OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MAT=results_balls/press_fit_notear.json
O=results_balls/nigiri_check7
DT=0.00005208333333333333
NG="2.5 4 20 -3 1 0 1.2 0 3.0 3.0 3.5 3.75"
mkdir -p $O/press
( t0=$(date +%s); python -u scripts/press_balls.py --mat $MAT --show --width-test --timestep $DT --out $O/press --nigiri $NG > $O/press/log.txt 2>&1
  echo "$(date) press exit $? $(( $(date +%s) - t0 ))s" ) &
( t0=$(date +%s); MUJOCO_GL=egl python -u scripts/press_video.py render --nigiri $NG --timestep $DT \
      --mat $MAT --out $O/video/press_video > $O/video.log 2>&1
  echo "$(date) video exit $? $(( $(date +%s) - t0 ))s" ) &
wait
echo "$(date) all done"

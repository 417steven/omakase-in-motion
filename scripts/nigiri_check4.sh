#!/usr/bin/env bash
# Fourth nigiri check (2026-12-09): the even-size lattice of nigiri_check3 (2.5 mm in the middle,
# 3.0 / 3.5 / 4.0 / 4.0 mm towards each end, 1054 balls, unbonded balls collide, no hard core) at
# smaller time steps - 1/19200 blew up at t = 6.17 s in nigiri_check2. Press + width at 1/28800 and
# 1/38400, and a press video at 1/38400. CPU only (video via EGL llvmpipe).
#   bash scripts/nigiri_check4.sh > results_balls/nigiri_check4.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/.."
source "${VENV:-$HOME/omakase_fragile/.venv}/bin/activate"
export PYTHONPATH=$PWD:$PWD/scripts OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MAT=results_balls/press_fit_notear.json
O=results_balls/nigiri_check4
D28=0.00003472222222222222; D38=0.00002604166666666667
mkdir -p $O
run() { local name=$1 DT=$2; shift 2; mkdir -p $O/$name
  ( t0=$(date +%s); python -u scripts/press_balls.py --mat $MAT --show --width-test --timestep $DT --out $O/$name "$@" > $O/$name/log.txt 2>&1
    echo "$(date) $name exit $? $(( $(date +%s) - t0 ))s" ) & }
run even_dt28800 $D28 --nigiri 2.5 4 20 3 1 0 1.2 0.5
run even_dt38400 $D38 --nigiri 2.5 4 20 3 1 0 1.2 0.5
( t0=$(date +%s); MUJOCO_GL=egl python -u scripts/press_video.py render --nigiri 2.5 4 20 3 1 0 1.2 0.5 --timestep $D38 \
      --mat $MAT --out $O/video_even_dt38400/press_video > $O/video_even_dt38400.log 2>&1
  echo "$(date) video_even_dt38400 exit $? $(( $(date +%s) - t0 ))s" ) &
wait
echo "$(date) all done"

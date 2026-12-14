#!/usr/bin/env bash
# Nigiri-shaped ball sushi (2026-12-09): flat bottom, rounded top and ends, small balls only in the
# middle 20 mm. Press + width test with and without ball-ball collisions (current material, not
# refitted), and a press video of the collision version. CPU only (server2; video via EGL llvmpipe).
#   bash scripts/nigiri_check.sh > results_balls/nigiri_check.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/.."
source "${VENV:-$HOME/omakase_fragile/.venv}/bin/activate"
export PYTHONPATH=$PWD:$PWD/scripts OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MAT=results_balls/press_fit_notear.json
O=results_balls/nigiri_check
DT=0.00005208333333333333
mkdir -p $O
python - <<'PY'
from omakase.ball_lattice import BallLattice
for c in (1, 0):
    L = BallLattice(grade=("nigiri", 2.5, 5, 20, 3, c))
    print(f"nigiri collide={c}: balls {L.N}, bonds {len(L.bonds)}, x cells mm {[round(1e3 * v, 2) for v in L.cells[0]]}", flush=True)
PY
run() { local name=$1; shift; mkdir -p $O/$name
  ( t0=$(date +%s); python -u scripts/press_balls.py --mat $MAT --show --width-test --timestep $DT --out $O/$name "$@" > $O/$name/log.txt 2>&1
    echo "$(date) $name exit $? $(( $(date +%s) - t0 ))s" ) & }
run nigiri_collide   --nigiri 2.5 5 20 3 1
run nigiri_nocollide --nigiri 2.5 5 20 3 0
( t0=$(date +%s); MUJOCO_GL=egl python -u scripts/press_video.py render --nigiri 2.5 5 20 3 1 --timestep $DT \
      --mat $MAT --out $O/video_collide/press_video > $O/video_collide.log 2>&1
  echo "$(date) video_collide exit $? $(( $(date +%s) - t0 ))s" ) &
( t0=$(date +%s); MUJOCO_GL=egl python -u scripts/press_video.py render --nigiri 2.5 5 20 3 0 --timestep $DT \
      --mat $MAT --out $O/video_nocollide/press_video > $O/video_nocollide.log 2>&1
  echo "$(date) video_nocollide exit $? $(( $(date +%s) - t0 ))s" ) &
wait
echo "$(date) all done"

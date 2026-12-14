#!/usr/bin/env bash
# Locally refined ball lattice (2026-12-09): does it press and squeeze like the uniform one?
# CPU only (MuJoCo); every run is one process, all in parallel.
#   bash scripts/grade_check.sh > results_balls/grade_check.log 2>&1
# Each run writes results_balls/grade_check/<name>/press_curve.json (+ width_test.json, log).
set -uo pipefail
cd "$(dirname "$0")/.."
source "${VENV:-$HOME/omakase_fragile/.venv}/bin/activate"
export PYTHONPATH=$PWD:$PWD/scripts OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MAT=results_balls/press_fit_notear.json
O=results_balls/grade_check
mkdir -p $O
run() { # name dt args...
  local name=$1 dt=$2; shift 2
  mkdir -p $O/$name
  ( t0=$(date +%s)
    python scripts/press_balls.py --mat $MAT --show --width-test --timestep $dt --out $O/$name "$@" > $O/$name/log.txt 2>&1
    echo "$(date) $name exit $? $(( $(date +%s) - t0 ))s" ) &
}
# reference: the fitted 54-ball model
run u54_dt9600       0.00010416666666666667 --n 6 3 3
# locally refined, same material, three time steps (stability)
run g25_dt19200      0.00005208333333333333 --grade 2.5 8 16 8
run g25_dt38400      0.00002604166666666667 --grade 2.5 8 16 8
run g3_dt19200       0.00005208333333333333 --grade 3 8 16 8
run g2_dt38400       0.00002604166666666667 --grade 2 8 16 10
# uniform fine lattices (what the refinement should approximate, at higher cost)
run u17x8x8_dt19200  0.00005208333333333333 --n 17 8 8
run u21x10x10_dt38400 0.00002604166666666667 --n 21 10 10
wait
echo "$(date) all done"

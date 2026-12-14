#!/usr/bin/env bash
# Second nigiri check (2026-12-09): the first blew up late in the press. Diagnose (time step vs
# bonded balls pressed through each other) and try the hard core. Press + width only, CPU.
#   bash scripts/nigiri_check2.sh > results_balls/nigiri_check2.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/.."
source "${VENV:-$HOME/omakase_fragile/.venv}/bin/activate"
export PYTHONPATH=$PWD:$PWD/scripts OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MAT=results_balls/press_fit_notear.json
O=results_balls/nigiri_check2
mkdir -p $O
run() { local name=$1 dt=$2; shift 2; mkdir -p $O/$name
  ( t0=$(date +%s); python -u scripts/press_balls.py --mat $MAT --show --width-test --timestep $dt --out $O/$name "$@" > $O/$name/log.txt 2>&1
    echo "$(date) $name exit $? $(( $(date +%s) - t0 ))s" ) & }
D19=0.00005208333333333333; D38=0.00002604166666666667
run core0_dt19200    $D19 --nigiri 2.5 5 20 3 1 0
run core0_dt38400    $D38 --nigiri 2.5 5 20 3 1 0
run core03_dt19200   $D19 --nigiri 2.5 5 20 3 1 0.3
run core05_dt19200   $D19 --nigiri 2.5 5 20 3 1 0.5
run core03_dt38400   $D38 --nigiri 2.5 5 20 3 1 0.3
wait
echo "$(date) all done"

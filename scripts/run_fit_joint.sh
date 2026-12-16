#!/usr/bin/env bash
# Joint material fit to both press tests (2026-12-15): the 8.7 g disk (2026-12-07) and the 25 x 31.5 mm
# Cello-finger pad (measurements/press_test_cello_pad.csv). Starts around the hard-contact fit r3_050.
# Every job runs both tests (~70 min on one core); 3 rounds of 96 jobs, as for fit_loafD_c.
#
#   server7:  nohup bash scripts/run_fit_joint.sh main  > results_balls/fit_joint_main_server7.log 2>&1 &
#             (coordinator + 72 workers + per-round press videos of both tests)
# 2026-12-16 rerun with each test on its own sushi (disk 24 mm, pad 29 mm tall), also trying fit_joint's best:
#   OUT=results_balls/fit_joint29 TESTS="disk tool29" AROUND=results_balls/fit_joint/results/r3_008.json \
#     nohup bash scripts/run_fit_joint.sh main > results_balls/fit_joint29_main_server7.log 2>&1 &
#   server2:  nohup bash scripts/run_fit_joint.sh work 24 > results_balls/fit_joint_work_server2.log 2>&1 &
#
# Everything is in files on the NAS (results_balls/fit_joint), so a restarted container just runs the
# same command again: finished jobs and rounds are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
source "${VENV:-$HOME/omakase_fragile/.venv}/bin/activate"
export PYTHONPATH=$PWD:$PWD/scripts MUJOCO_GL=egl OMP_NUM_THREADS=1
OUT=${OUT:-results_balls/fit_joint}
TESTS=${TESTS:-"disk tool"}
AROUND=${AROUND:-}
mode=${1:-main}; procs=${2:-72}

if [ "$mode" = main ]; then
  python -u scripts/press_fit_queue.py coord --out $OUT --tests $TESTS ${AROUND:+--around $AROUND} --rounds 3 --per-round 96 \
      --mat results_balls/fit_loafD_c/press_fit.json --contact-tc 0.0005 --timestep 3.223454519070822e-05 \
      --nigiri 2.5 4 20 -3 1 0 1.2 0 3.0 3.0 3.5 3.75 --min-done 0.9 --lag 1800 \
      > ${OUT}_coord.log 2>&1 &
  sleep 20                                    # round 1's jobs are written before the workers look
  python -u scripts/fit_video_watch.py --fit $OUT --rounds 3 --log ${OUT}_coord.log > ${OUT}_videos.log 2>&1 &
fi
python -u scripts/press_fit_queue.py work --out $OUT --procs $procs
wait

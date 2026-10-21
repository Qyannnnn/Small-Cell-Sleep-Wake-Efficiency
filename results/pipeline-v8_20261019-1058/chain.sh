#!/bin/bash
# v8 self-running pipeline: fair agent comparison with ONE shared drop weight w_L for every agent (training reward
# identical across agents; test unchanged). Two arms run in parallel, 5 seeds, synthetic loads + Milan week:
#   final-v8-wl3: every agent w_L 3 (CP2 default). New: fed-ddqn, ind-ddqn. Reused from v6 (same args): fed-ppo, fed-qlearning.
#   final-v8-wl6: every agent w_L 6.                New: fed-ppo, fed-qlearning. Reused from v6 (same args): fed-ddqn, ind-ddqn.
# Settings per agent = grid-v5 runs re-ranked with grid-search.py --only w_loss=<W> (grid-v8-wl3/wl6, no new grid training).
P=$(cd "$(dirname "$0")" && pwd)          # results/pipeline-v8_<YYYYMMDD-HHMM>
TS=${P##*_}
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
PY=.venv/bin/python
LOG=$P/pipeline.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG; }
V6=results/final-v6-5seeds-week_20261017-0223
G3=results/grid-v8-wl3_20261019-1057
G6=results/grid-v8-wl6_20261019-1057
F3=results/final-v8-wl3_$TS
F6=results/final-v8-wl6_$TS
SEEDS="13 10013 20013 30013 40013"

link_reused() {  # $1 = target folder, rest = methods reused from v6
  F=$1; shift
  mkdir -p $F/training $F/evaluation
  for m in "$@"; do
    for d in $V6/training/$m-seed*; do cp -al "$d" $F/training/; done
    for d in $V6/evaluation/$m-seed*; do cp -al "$d" $F/evaluation/; done
  done
  for d in $V6/evaluation/always-active-*; do cp -al "$d" $F/evaluation/; done
  say "$(basename $F): linked v6 runs of $* ($(ls -d $F/training/*/ | wc -l) trainings, $(ls -d $F/evaluation/*/ | wc -l) evaluations)"
}

arm() {  # $1 = folder, $2 = grid, $3 = parallel
  $PY run-final-experiment.py --grid-dir $2 --trace traces/milan-week.csv --fedavg-interval 1000 --fedavg-scope all \
      --methods fed-ddqn fed-ppo fed-qlearning ind-ddqn --seeds $SEEDS --episodes 600 --parallel $3 --output $1 > $P/$(basename $1).stdout 2>&1
  say "$(basename $1): exit=$? ; $(tail -1 $1/pipeline.log)"
}

say "v8 pipeline started: shared w_L for all agents; $F3 (w_L 3) and $F6 (w_L 6)"
link_reused $F3 fed-ppo fed-qlearning
link_reused $F6 fed-ddqn ind-ddqn
arm $F3 $G3 10 & arm $F6 $G6 9 & wait

for F in $F3 $F6; do
  mkdir -p $F/pipeline
  cp $P/chain.sh $P/pipeline.log $F/pipeline/ 2>/dev/null
done
{
  printf '\n'
  printf '%-40s %-37s %-59s %s\n' "$(basename $P)" "-" "v8 self-running pipeline (shared w_L 3 and 6 for all agents)" "n/a"
  printf '%-40s %-37s %-59s %s\n' "$(basename $G3)" "-" "v5 grid runs re-ranked with w_L = 3 for every agent" "yes"
  printf '%-40s %-37s %-59s %s\n' "$(basename $G6)" "-" "v5 grid runs re-ranked with w_L = 6 for every agent" "yes"
  printf '%-40s %-37s %-59s %s\n' "$(basename $F3)" "-" "v8 final: all agents w_L 3, 5 seeds, Milan week" "yes"
  printf '%-40s %-37s %-59s %s\n' "$(basename $F6)" "-" "v8 final: all agents w_L 6, 5 seeds, Milan week" "yes"
} >> results/INDEX.txt
say "CHAIN DONE"

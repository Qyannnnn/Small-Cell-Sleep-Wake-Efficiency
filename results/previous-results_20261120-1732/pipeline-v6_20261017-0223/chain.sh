#!/bin/bash
# v6 self-running pipeline (robustness of the v5 results), two branches in parallel:
#  A  final-v6-5seeds-week: the v5 methods with 2 more training seeds (30013, 40013 -> 5 seeds) and the Milan test
#     extended to a full week (Mon 4 - Sun 10 Nov 2013). v5 runs/evaluations (seeds 13/10013/20013, days 06/10) are
#     hard-linked and not re-run: training and evaluation are deterministic, and the 06/10 trace rows are identical.
#  B  grid-v6-ppo-lowwl (PPO, w_L in {1, 2}, v5 rules) -> final-v7-ppo-lowwl (5 seeds, same tests as A).
P=$(cd "$(dirname "$0")" && pwd)          # results/pipeline-v6_<YYYYMMDD-HHMM>
TS=${P##*_}
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
PY=.venv/bin/python
LOG=$P/pipeline.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG; }
V5=results/final-v5-3agents-qos_20261016-2030
G5=results/grid-v5-qos_20261016-1504
F6=results/final-v6-5seeds-week_$TS
G6=results/grid-v6-ppo-lowwl_$TS
F7=results/final-v7-ppo-lowwl_$TS
SEEDS="13 10013 20013 30013 40013"
TRACE=traces/milan-week.csv

branch_a() {
  mkdir -p $F6/training $F6/evaluation
  for d in $V5/training/*-seed*; do [ -d "$d" ] && cp -al "$d" $F6/training/; done
  cp -l $V5/training/*.stdout $F6/training/ 2>/dev/null
  cp -al $V5/evaluation/. $F6/evaluation/
  say "A: linked $(ls -d $F6/training/*-seed*/ | wc -l) v5 trainings and $(ls -d $F6/evaluation/*/ | wc -l) v5 evaluations into $F6"
  $PY run-final-experiment.py --grid-dir $G5 --trace $TRACE --fedavg-interval 1000 --fedavg-scope all \
      --methods fed-ddqn fed-ppo fed-qlearning ind-ddqn --seeds $SEEDS --episodes 600 --parallel 12 --output $F6 > $P/final-v6.stdout 2>&1
  say "A: final-v6 exit=$? ; $(tail -1 $F6/pipeline.log)"
}

branch_b() {
  say "B: PPO low-w_L grid -> $G6"
  $PY grid-search.py --preset v6ppo --algos ppo --fedavg-interval 1000 --fedavg-scope all --parallel 8 --output $G6 > $P/grid-v6ppo.log 2>&1
  say "B: grid exit=$? ; $(grep -h '^BEST' $G6/ranking.txt 2>/dev/null | tr '\n' ' ')"
  [ -f $G6/best.json ] || { say "B: no best.json - skipping final-v7"; return; }
  $PY run-final-experiment.py --grid-dir $G6 --trace $TRACE --fedavg-interval 1000 --fedavg-scope all \
      --methods fed-ppo --seeds $SEEDS --episodes 600 --parallel 9 --output $F7 > $P/final-v7.stdout 2>&1
  say "B: final-v7 exit=$? ; $(tail -1 $F7/pipeline.log)"
}

say "v6 pipeline started: A = 5 seeds + Milan week ($F6), B = PPO w_L 1/2 grid + final ($G6, $F7)"
branch_a & branch_b & wait

for F in $F6 $F7; do
  [ -d $F ] || continue
  mkdir -p $F/pipeline
  cp $P/chain.sh $P/pipeline.log $F/pipeline/ 2>/dev/null
done
cp $P/grid-v6ppo.log $F7/pipeline/ 2>/dev/null
{
  printf '\n'
  printf '%-40s %-37s %-59s %s\n' "$(basename $P)" "-" "v6 self-running pipeline (5 seeds + Milan week; PPO low w_L)" "n/a"
  printf '%-40s %-37s %-59s %s\n' "$(basename $F6)" "-" "v6 final: v5 methods, 5 seeds, Milan full week 4-10 Nov" "yes"
  printf '%-40s %-37s %-59s %s\n' "$(basename $G6)" "-" "v6 grid: PPO w_L 1/2, v5 rules" "yes"
  printf '%-40s %-37s %-59s %s\n' "$(basename $F7)" "-" "v7 final: fed-PPO with low-w_L grid choice, 5 seeds, Milan week" "yes"
} >> results/INDEX.txt
say "CHAIN DONE"

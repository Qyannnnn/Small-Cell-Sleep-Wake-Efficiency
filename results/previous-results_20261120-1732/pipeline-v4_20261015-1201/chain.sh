#!/bin/bash
# Self-running pipeline: step 1 (FedAvg fix) -> decision -> grid search (DDQN/PPO/Q-learning) -> final run.
SP=$(cd "$(dirname "$0")" && pwd)
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
PY=.venv/bin/python
STEP1=results/step1-fedavg_20261015-112845
V3=results/FYP_DDQN_v3_20261015-010446
LOG=results/chain-v4.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG; }
H="--lr 0.001 --gamma 0.99 --epsilon-horizon 40000 --target-sync 500 --episodes 600 --methods fed-ddqn --parallel 3"

say "chain started; waiting for step 1"
while true; do
  done_all=1
  for v in interval1000-all interval100-hidden; do
    grep -q "FINAL DONE" $STEP1/$v/pipeline.log 2>/dev/null || done_all=0
  done
  [ $done_all = 1 ] && break
  if ! pgrep -f "run-final-experiment.py.*step1-fedavg" > /dev/null; then
    # Step 1 processes died (e.g. the session that started them closed): restart unfinished variants.
    for v in interval1000-all interval100-hidden; do
      grep -q "FINAL DONE" $STEP1/$v/pipeline.log 2>/dev/null && continue
      for r in $STEP1/$v/training/*-seed*/; do [ -f $r/summary.json ] || rm -rf $r; done
      for e in $STEP1/$v/evaluation/*/; do [ -f $e/summary.json ] || rm -rf $e; done
      i=${v#interval}; i=${i%-*}; s=${v#*-}
      say "restarting step 1 variant $v"
      $PY run-final-experiment.py $H --fedavg-interval $i --fedavg-scope $s --output $STEP1/$v >> $LOG 2>&1 &
    done
    sleep 30
  fi
  sleep 60
done
say "step 1 done"
$PY $SP/decide_fedavg.py $STEP1 $V3 | tee -a $LOG
read INTERVAL SCOPE PREFIX NAME < <(grep '^CHOICE' $LOG | tail -1 | cut -d' ' -f2-)
say "FedAvg choice: interval $INTERVAL scope $SCOPE"

TS=$(date +%Y%m%d-%H%M%S)
GRID=results/grid_v4_$TS
say "grid search -> $GRID"
$PY grid-search.py --algos ddqn ppo qlearning --fedavg-interval $INTERVAL --fedavg-scope $SCOPE --parallel 18 --output $GRID > $GRID.log 2>&1
say "grid exit=$? ; $(grep -h '^BEST' $GRID/ranking.txt | tr '\n' ' ')"
cp $SP/chain.sh $SP/decide_fedavg.py $SP/final_reuse.py $GRID/ 2>/dev/null

REUSE=$($PY $SP/final_reuse.py $GRID/best.json $PREFIX $V3/training/independent)
say "final run (reuse: ${REUSE:-none})"
$PY run-final-experiment.py --grid-dir $GRID --trace traces/milan-loads.csv --fedavg-interval $INTERVAL --fedavg-scope $SCOPE \
    --methods fed-ddqn fed-ppo fed-qlearning ind-ddqn ${REUSE:+--reuse $REUSE} --episodes 600 --parallel 18 \
    --name FYP_DFDRLASM_v4 >> $LOG 2>&1
say "final exit=$? ; $(ls -d results/FYP_DFDRLASM_v4_* | tail -1)"
cp $STEP1/decision.json $(ls -d results/FYP_DFDRLASM_v4_* | tail -1)/grid/fedavg-decision.json 2>/dev/null
say "CHAIN DONE"

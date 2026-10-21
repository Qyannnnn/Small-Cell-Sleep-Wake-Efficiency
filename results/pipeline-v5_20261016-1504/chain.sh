#!/bin/bash
# v5 self-running pipeline: QoS-aware unified grid (preset v5) -> final v5 run -> evidence + INDEX rows.
P=$(cd "$(dirname "$0")" && pwd)          # results/pipeline-v5_<YYYYMMDD-HHMM>
TS=${P##*_}
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
PY=.venv/bin/python
LOG=$P/pipeline.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG; }

G=results/grid-v5-qos_$TS
say "v5 pipeline started; grid -> $G (preset v5: gamma 0.99, w_L 3/6/10, 2 seeds, drop <= 2% at 0.1/0.3/0.7/1.0)"
$PY grid-search.py --preset v5 --fedavg-interval 1000 --fedavg-scope all --parallel 18 --output $G > $P/grid.log 2>&1
rc=$?
say "grid exit=$rc ; $(grep -h '^BEST' $G/ranking.txt 2>/dev/null | tr '\n' ' ')"
[ -f $G/best.json ] || { say "no best.json - stopping"; exit 1; }

say "final v5 run"
$PY run-final-experiment.py --grid-dir $G --trace traces/milan-loads.csv --fedavg-interval 1000 --fedavg-scope all \
    --methods fed-ddqn fed-ppo fed-qlearning ind-ddqn --episodes 600 --parallel 18 --label 3agents-qos > $P/final.stdout 2>&1
rc=$?
F=$(ls -d results/final-v5-* 2>/dev/null | tail -1)
say "final exit=$rc ; $F"

if [ -n "$F" ]; then
  mkdir -p $F/pipeline
  cp $P/chain.sh $P/pipeline.log $P/grid.log $F/pipeline/ 2>/dev/null
  {
    printf '\n'
    printf '%-40s %-37s %-59s %s\n' "$(basename $P)" "-" "v5 self-running pipeline scripts and log" "n/a"
    printf '%-40s %-37s %-59s %s\n' "$(basename $G)" "-" "v5 grid: gamma .99, w_L 3/6/10, 2 seeds, drop <= 2% every load" "yes"
    printf '%-40s %-37s %-59s %s\n' "$(basename $F)" "-" "v5 final: QoS-aware DDQN/PPO/Q-learning + Milan, 3 seeds" "yes"
  } >> results/INDEX.txt
fi
say "CHAIN DONE"

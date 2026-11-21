#!/bin/bash
# v9 self-running pipeline: full grid with equal tuning effort (8 settings per agent, 3 seeds, w_L 3 and 6), then
# final training (5 seeds) and testing (synthetic loads + Milan week) with ONE shared w_L per arm.
#   grid part Q  (Q-learning)  starts now on the cores v8 leaves free (5 in parallel)
#   grid part DP (DDQN + PPO)  starts when pipeline-v8 reports CHAIN DONE (18 in parallel)
# Grid runs with identical training configs in grid-v5/grid-v4 are hard-linked (grid-search.py --reuse-from).
P=$(cd "$(dirname "$0")" && pwd)          # results/pipeline-v9_<YYYYMMDD-HHMM>
TS=${P##*_}
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
PY=.venv/bin/python
LOG=$P/pipeline.log
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG; }
G=results/grid-v9-fair_$TS
REUSE="results/grid-v5-qos_20261016-1504 results/grid-v4-3agents_20261015-1659"
V8LOG=$(ls results/pipeline-v8_*/pipeline.log | tail -1)
GRID="--preset v9 --fedavg-interval 1000 --fedavg-scope all --reuse-from $REUSE --output $G"

mkdir -p $G
cp -al results/grid-v5-qos_20261016-1504/baseline $G/   # always-ACTIVE validation: same seed and loads, deterministic
say "v9 pipeline started; grid -> $G (8 settings per agent x w_L 3/6 x 3 seeds)"

part_q() {
  $PY grid-search.py $GRID --algos qlearning --parallel 5 > $P/grid-qlearning.log 2>&1
  say "grid part Q exit=$?"
}
part_dp() {
  until grep -q 'CHAIN DONE' $V8LOG 2>/dev/null; do sleep 120; done
  say "v8 finished; starting grid part DDQN+PPO"
  $PY grid-search.py $GRID --algos ddqn ppo --parallel 18 > $P/grid-ddqn-ppo.log 2>&1
  say "grid part DP exit=$?"
}
part_q & part_dp & wait
say "grid training done: $(cat $P/grid-*.log | grep -c 'reused (hard link)') reused, $(cat $P/grid-*.log | grep -c 'training exit=0') trained, $(cat $P/grid-*.log | grep -c 'training exit=[1-9]') failed"

for W in 3 6; do
  GW=results/grid-v9-wl${W}_$TS
  mkdir -p $GW
  for a in ddqn ppo qlearning baseline; do cp -al $G/$a $GW/; done
  $PY grid-search.py --preset v9 --rank-only --only w_loss=$W --output $GW > $GW/rank.log 2>&1
  say "rank w_L $W exit=$? ; $(grep -h '^BEST' $GW/ranking.txt | tr '\n' ' ')"
done

final_arm() {  # $1 = w_L, $2 = parallel
  F=results/final-v9-wl$1_$TS; GW=results/grid-v9-wl$1_$TS
  $PY $P/link_finals.py $F $GW $(ls -d results/final-v8-wl$1_* 2>/dev/null) results/final-v6-5seeds-week_20261017-0223 > $P/link-wl$1.log 2>&1
  say "final w_L $1: $(tr '\n' ';' < $P/link-wl$1.log)"
  $PY run-final-experiment.py --grid-dir $GW --trace traces/milan-week.csv --fedavg-interval 1000 --fedavg-scope all \
      --methods fed-ddqn fed-ppo fed-qlearning ind-ddqn --seeds 13 10013 20013 30013 40013 --episodes 600 --parallel $2 \
      --output $F > $P/final-wl$1.stdout 2>&1
  say "final w_L $1 exit=$? ; $(tail -1 $F/pipeline.log)"
  mkdir -p $F/pipeline; cp $P/chain.sh $P/link_finals.py $P/link-wl$1.log $F/pipeline/
}
final_arm 3 9 & final_arm 6 9 & wait
for F in results/final-v9-wl3_$TS results/final-v9-wl6_$TS; do cp $P/pipeline.log $F/pipeline/ 2>/dev/null; done
{
  printf '\n'
  printf '%-40s %-37s %-59s %s\n' "$(basename $P)" "-" "v9 self-running pipeline (full grid, shared w_L, finals)" "n/a"
  printf '%-40s %-37s %-59s %s\n' "$(basename $G)" "-" "v9 grid: 8 settings/agent x w_L 3,6 x 3 seeds (46 runs reused)" "yes"
  printf '%-40s %-37s %-59s %s\n' "grid-v9-wl3_$TS" "-" "v9 grid ranked with w_L = 3 for every agent" "yes"
  printf '%-40s %-37s %-59s %s\n' "grid-v9-wl6_$TS" "-" "v9 grid ranked with w_L = 6 for every agent" "yes"
  printf '%-40s %-37s %-59s %s\n' "final-v9-wl3_$TS" "-" "v9 final: all agents w_L 3, full-grid settings, 5 seeds, Milan week" "yes"
  printf '%-40s %-37s %-59s %s\n' "final-v9-wl6_$TS" "-" "v9 final: all agents w_L 6, full-grid settings, 5 seeds, Milan week" "yes"
} >> results/INDEX.txt
say "CHAIN DONE"

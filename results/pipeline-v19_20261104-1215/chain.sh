# v19 pipeline (user decisions 4 Nov 2026): supervisor layout (5 SBS, fixed 42 UEs 10/10/10/7/5, layouts/v19-ue-positions.csv),
# reward weights E 1, R 2, L 3, D 2, C 0.2 for every agent, DDQN n-step 16, a new grid search for all 4 agents,
# model checkpoints every 50 episodes, tested model = highest validation reward with drop <= 5% (seed 90000).
#
# Safe to restart: every step skips what is finished (summary.json PASS), training resumes from resume.pt,
# unfinished tests are moved to incomplete/ and run again. After a crash or reboot just start this script again:
#   setsid nohup bash results/pipeline-v19_20261104-1215/chain.sh > results/pipeline-v19_20261104-1215/chain.out 2>&1 &

cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
PY=.venv/bin/python
TS=20261104-1215
Q=results/pipeline-v19_$TS
G=results/grid-v19-fair_$TS
F=results/final-v19-fixed42_$TS
SEEDS="13 10013 20013 30013 40013"
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $Q/pipeline.log; }

# step <name> <command...>: run a step; if it fails, run it once more (it resumes), then stop the chain.
step() {
  local name=$1; shift
  say "START $name"
  "$@"; local rc=$?
  if [ $rc -ne 0 ]; then
    say "$name exit=$rc, retrying once (resumes where it stopped)"
    "$@"; rc=$?
  fi
  say "END $name exit=$rc"
  [ $rc -eq 0 ] || { say "CHAIN STOPPED at $name"; exit 1; }
}

say "v19 chain started (commit $(git rev-parse --short HEAD) + uncommitted v19 edits)"


# ---- 1. grid search: 8 settings per agent x 3 seeds, 370 episodes each ----
# Preset v19 in grid-search.py: DDQN n-step 16, v19 weights; best = highest validation reward with drop <= 5%
# (seed 1000) at loads 0.1/0.3/0.7/1.0 in every seed. Output: $G/best.json, ranking.txt, grid_search.png.
step grid $PY grid-search.py --preset v19 --env v19 --fedavg-interval 1000 --parallel 24 --output $G
[ -f $G/best.json ] || { say "CHAIN STOPPED: no best.json"; exit 1; }


# ---- 2. final training: 4 agents x 5 seeds x 600 episodes ----
# Settings from the grid's best.json; model checkpoint every 50 episodes; resume checkpoint every 10.
# --train-only: stop after training (exit 1 if any run is not PASS, so the step retries/resumes it).
COMMONF="--env v19 --grid-dir $G --seeds $SEEDS --episodes 600 --fedavg-interval 1000 --label fixed42 --output $F"
step training $PY run-final-experiment.py $COMMONF --checkpoint-every 50 --train-only --parallel 20


# ---- 3. choose the tested checkpoint of every run ----
# Validation seed 90000, loads 0.3/0.7/1.0, 2 episodes; checkpoints from episode 200; rule as above.
step selection $PY select-checkpoint.py --final-dir $F --env v19 --parallel 24


# ---- 4. test seeds: 150 random-load seeds, then 150 seeds at each fixed load ----
# Chosen models (selected/) and always ACTIVE on the same 150 unseen traffic patterns.
step test-random $PY run-test-seeds.py --env v19 --final-dir $F --models selected --n 150 --output results/test-seeds-v19_$TS --parallel 24
for L in 0.3 0.5 1.0; do
  step test-load$L $PY run-test-seeds.py --env v19 --final-dir $F --models selected --n 150 --low $L --high $L \
       --output results/test-seeds-v19-load${L}_$TS --parallel 24
done


# ---- 5. CP2 fixed loads 0.1-2.0 and the Milan week, chosen models ----
# run-final-experiment.py skips the finished training and evaluates the selected models, then verification and plots.
step milan $PY run-final-experiment.py $COMMONF --models selected --trace traces/milan-week.csv --parallel 24

say "CHAIN DONE (v19)"

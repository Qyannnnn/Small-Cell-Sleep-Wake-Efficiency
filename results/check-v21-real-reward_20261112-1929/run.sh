# v21 real-unit reward check: env v21 (--reward-mode real), seed 90000, load 0.5, 1 episode.
# Always ACTIVE should match the preview (results/check-v21-served-sinr_20261112-1720/reward_preview2.txt: 293.5 per step,
# +151.5 E, +182.8 R, -40.7 D) since it is the same seed and network. Plus a 2-episode DDQN training smoke test.
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
OUT=$(dirname $0)
ARGS=$(.venv/bin/python -c 'import envs; print(" ".join(envs.ENVS["v21"]["args"]))')
.venv/bin/python run-all-active-baseline.py $ARGS --episodes 1 --seed 90000 --load 0.5 --fixed-action 0 \
  --output $OUT/always-active > $OUT/always-active.stdout 2>&1 &
.venv/bin/python train-ddqn-mbs-experiment.py $ARGS --episodes 2 --seed 13 --load 0.5 \
  --output $OUT/ddqn-smoke > $OUT/ddqn-smoke.stdout 2>&1 &
wait

# Part 4: Always ACTIVE at loads 0.1 and 1.0 on env v21 (now MBS 43 dBm), seed 90000, 1 episode. With the part 3
# runs this gives the real reward-ingredient sizes (W saved, Mbps, drops, delay, switches) for the v21 reward step.
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
OUT=results/check-v21-served-sinr_20261112-1720
ARGS=$(.venv/bin/python -c 'import envs; print(" ".join(envs.ENVS["v21"]["args"]))')
for l in 0.1 1; do
  .venv/bin/python run-all-active-baseline.py $ARGS --episodes 1 --seed 90000 --load $l --fixed-action 0 \
    --output $OUT/mbs43-action0-l$l > $OUT/mbs43-action0-l$l.stdout 2>&1 &
done
wait

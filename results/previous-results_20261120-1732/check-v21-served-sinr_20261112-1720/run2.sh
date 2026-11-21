# Part 2: always SM3 (all SBSs asleep, every user on the MBS) at loads 0.1, 0.3, 1.0 on env v21, seed 90000, 1 episode.
# Compares with v17 (calibration-v17-mbs_20261102-2156: all-asleep lost 0% at load 0.3, 23% at 0.7, 41% at 1.0).
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
OUT=results/check-v21-served-sinr_20261112-1720
ARGS=$(.venv/bin/python -c 'import envs; print(" ".join(envs.ENVS["v21"]["args"]))')
for l in 0.1 0.3 1; do
  .venv/bin/python run-all-active-baseline.py $ARGS --episodes 1 --seed 90000 --load $l --fixed-action 3 \
    --output $OUT/action3-l$l > $OUT/action3-l$l.stdout 2>&1 &
done
wait

# Part 3: the same all-asleep check with the MBS at 43 dBm (macro power, as v13; 23 dBm in v19/v21). The MBS has its
# own 3.6 GHz carrier, so its power does not interfere with SBS users. Plus Always ACTIVE at load 0.5 with 43 dBm.
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
OUT=results/check-v21-served-sinr_20261112-1720
ARGS=$(.venv/bin/python -c 'import envs; print(" ".join(envs.ENVS["v21"]["args"]))')
for l in 0.1 0.3 0.5 1; do
  .venv/bin/python run-all-active-baseline.py $ARGS --mbs-tx-power-dbm 43 --episodes 1 --seed 90000 --load $l --fixed-action 3 \
    --output $OUT/mbs43-action3-l$l > $OUT/mbs43-action3-l$l.stdout 2>&1 &
done
.venv/bin/python run-all-active-baseline.py $ARGS --mbs-tx-power-dbm 43 --episodes 1 --seed 90000 --load 0.5 --fixed-action 0 \
  --output $OUT/mbs43-action0-l0.5 > $OUT/mbs43-action0-l0.5.stdout 2>&1 &
wait

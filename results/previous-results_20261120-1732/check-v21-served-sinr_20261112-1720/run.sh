# v21 check of the new served SINR (SBS link while the SBS serves, MBS link while it sleeps): env v21, load 0.5,
# seed 90000, 1 episode each of Always ACTIVE (0), always SM1 (1) and always SM3 (3). Expect: same served SINR as the
# SBS SINR for Always ACTIVE, lower served SINR when SBSs sleep (users on the far MBS).
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
OUT=$(dirname $0)
ARGS=$(.venv/bin/python -c 'import envs; print(" ".join(envs.ENVS["v21"]["args"]))')
for a in 0 1 3; do
  .venv/bin/python run-all-active-baseline.py $ARGS --episodes 1 --seed 90000 --load 0.5 --fixed-action $a \
    --output $OUT/action$a > $OUT/action$a.stdout 2>&1 &
done
wait

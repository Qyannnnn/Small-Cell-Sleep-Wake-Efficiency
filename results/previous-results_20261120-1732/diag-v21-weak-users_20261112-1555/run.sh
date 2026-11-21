# Why do users below ~13 dB lose so many packets? One Always ACTIVE episode with the NR transmission log
# (MCS, block errors, HARQ) for the v21 candidate (1x1 antenna + 80% indoor) and the v20 radio (ref), load 0.5.
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
OUT=results/diag-v21-weak-users_20261112-1555
BASE="--backend nr --agents 5 --sbs 5 --ues-per-sbs 2 --steps 128 --mbs-offload
  --ue-positions layouts/v19-ue-positions.csv --ue-traffic-ref 40 --traffic-ref 5 --r-ref-mbps 26
  --sinr-min-db 30 --sinr-max-db 70 --mbs-packets-per-step 2 --mbs-capacity 20 --weights 1 2 3 2 0.2
  --fixed-action 0 --episodes 1 --seed 90000 --load 0.5 --nr-diagnostics"
.venv/bin/python run-all-active-baseline.py $BASE --antenna-side 1 --indoor-share 0.8 --output $OUT/ant1-in80 > $OUT/ant1-in80.stdout 2>&1 &
.venv/bin/python run-all-active-baseline.py $BASE --output $OUT/ref > $OUT/ref.stdout 2>&1 &
wait
echo "all done"

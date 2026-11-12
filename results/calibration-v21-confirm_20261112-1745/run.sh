# v21 network candidate confirmation: 10-60 m layout, 1x1 antenna, all users indoor (light walls), Always ACTIVE.
# Full load range like calibration-v19-always-active (seed 90000, 3 episodes) + a second seed (91000) at 0.5 and 1.0,
# because which users are indoor is random per seed. Pass: drop < 3% up to load 1.0, network SINR ~20-25 dB.
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
OUT=results/calibration-v21-confirm_20261112-1745
NET="--backend nr --agents 5 --sbs 5 --ues-per-sbs 2 --steps 128 --mbs-offload
  --ue-positions layouts/v21-ue-positions-60m.csv --antenna-side 1 --indoor-share 1
  --ue-traffic-ref 40 --traffic-ref 5 --r-ref-mbps 26
  --sinr-min-db 30 --sinr-max-db 70 --mbs-packets-per-step 2 --mbs-capacity 20 --weights 1 2 3 2 0.2 --fixed-action 0"
for load in 0.1 0.3 0.5 0.7 1 1.5 2; do
  .venv/bin/python run-all-active-baseline.py $NET --episodes 3 --seed 90000 --load $load \
    --output $OUT/s90000-l$load > $OUT/s90000-l$load.stdout 2>&1 &
done
for load in 0.5 1; do
  .venv/bin/python run-all-active-baseline.py $NET --episodes 2 --seed 91000 --load $load \
    --output $OUT/s91000-l$load > $OUT/s91000-l$load.stdout 2>&1 &
done
wait
echo "all done"

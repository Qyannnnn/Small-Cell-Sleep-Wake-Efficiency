# v21 network confirmation, 10-50 m layout (10-60 m was borderline: seed 91000 drop 9.9% at load 1,
# see calibration-v21-confirm_20261112-1745). 1x1 antenna, all users indoor (light walls), Always ACTIVE.
# Seed 90000 over the full load range (3 episodes) + seeds 91000 and 92000 at loads 0.5 and 1.0 (wall luck differs per seed).
# Pass: drop < 3% up to load 1.0 on every seed, network SINR ~20-26 dB.
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
OUT=results/calibration-v21-confirm50_20261112-1815
NET="--backend nr --agents 5 --sbs 5 --ues-per-sbs 2 --steps 128 --mbs-offload
  --ue-positions layouts/v21-ue-positions-50m.csv --antenna-side 1 --indoor-share 1
  --ue-traffic-ref 40 --traffic-ref 5 --r-ref-mbps 26
  --sinr-min-db 30 --sinr-max-db 70 --mbs-packets-per-step 2 --mbs-capacity 20 --weights 1 2 3 2 0.2 --fixed-action 0"
for load in 0.1 0.3 0.5 0.7 1 1.5 2; do
  .venv/bin/python run-all-active-baseline.py $NET --episodes 3 --seed 90000 --load $load \
    --output $OUT/s90000-l$load > $OUT/s90000-l$load.stdout 2>&1 &
done
for seed in 91000 92000; do
  for load in 0.5 1; do
    .venv/bin/python run-all-active-baseline.py $NET --episodes 2 --seed $seed --load $load \
      --output $OUT/s$seed-l$load > $OUT/s$seed-l$load.stdout 2>&1 &
  done
done
wait
echo "all done"

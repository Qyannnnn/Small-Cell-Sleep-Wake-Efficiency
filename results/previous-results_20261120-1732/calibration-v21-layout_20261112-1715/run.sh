# v21 layout test (option B): users pulled closer to their SBS (10-50 m or 10-60 m), 1x1 antenna, indoor walls.
# Target: Always ACTIVE network SINR ~20-23 dB (previous student's report ~22 dB) and drop < 3% at load 1.0.
# in100 = all users indoor with light (low-loss) walls, so the wall costs everyone a similar amount (no weak outliers);
# in80 = 80% indoor (light walls); in100h = all indoor, 20% heavy walls.
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
OUT=results/calibration-v21-layout_20261112-1715
COMMON="--backend nr --agents 5 --sbs 5 --ues-per-sbs 2 --steps 128 --mbs-offload
  --ue-traffic-ref 40 --traffic-ref 5 --r-ref-mbps 26
  --sinr-min-db 30 --sinr-max-db 70 --mbs-packets-per-step 2 --mbs-capacity 20 --weights 1 2 3 2 0.2
  --fixed-action 0 --episodes 2 --seed 90000 --antenna-side 1"

declare -A CFG=(
  [50m-in100]="--ue-positions layouts/v21-ue-positions-50m.csv --indoor-share 1"
  [50m-in80]="--ue-positions layouts/v21-ue-positions-50m.csv --indoor-share 0.8"
  [50m-in100h]="--ue-positions layouts/v21-ue-positions-50m.csv --indoor-share 1 --o2i-low-loss-share 0.8"
  [60m-in100]="--ue-positions layouts/v21-ue-positions-60m.csv --indoor-share 1"
  [60m-in80]="--ue-positions layouts/v21-ue-positions-60m.csv --indoor-share 0.8"
  [60m-in100h]="--ue-positions layouts/v21-ue-positions-60m.csv --indoor-share 1 --o2i-low-loss-share 0.8"
)
for name in "${!CFG[@]}"; do
  for load in 0.5 1; do
    .venv/bin/python run-all-active-baseline.py $COMMON ${CFG[$name]} --load $load \
      --output $OUT/$name-l$load > $OUT/$name-l$load.stdout 2>&1 &
  done
done
wait
echo "all done"

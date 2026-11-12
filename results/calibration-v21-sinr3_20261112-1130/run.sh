# v21 SINR calibration, round 3: does an OFDMA scheduler stop the low-SINR users from dropping?
# Round 2 (calibration-v21-sinr2_20261112-1030): network SINR ~20-22 dB is easy (1x1 antenna + 60-80% indoor), but users
# below ~13 dB drop 15-98% of their packets (all expiry > 50 ms) with TDMA round robin (one user per slot), even at
# half traffic. OFDMA serves several users per slot; PF favours users at their good moments.
# Target: Always ACTIVE network SINR ~20-23 dB and drop < 3% at load 1.0.
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
OUT=results/calibration-v21-sinr3_20261112-1130
BASE="--backend nr --agents 5 --sbs 5 --ues-per-sbs 2 --steps 128 --mbs-offload
  --ue-positions layouts/v19-ue-positions.csv --ue-traffic-ref 40 --traffic-ref 5 --r-ref-mbps 26
  --sinr-min-db 30 --sinr-max-db 70 --mbs-packets-per-step 2 --mbs-capacity 20 --weights 1 2 3 2 0.2
  --fixed-action 0 --episodes 2 --seed 90000"

declare -A CFG=(
  [ant1-in60-ofdmarr]="--antenna-side 1 --indoor-share 0.6 --scheduler ofdma-rr"
  [ant1-in60-ofdmapf]="--antenna-side 1 --indoor-share 0.6 --scheduler ofdma-pf"
  [ant1-in80-ofdmapf]="--antenna-side 1 --indoor-share 0.8 --scheduler ofdma-pf"
  [ant1-in60-bw40-ofdmapf]="--antenna-side 1 --indoor-share 0.6 --sbs-bandwidth-mhz 40 --scheduler ofdma-pf"
  [ant1-in80-bw40-ofdmapf]="--antenna-side 1 --indoor-share 0.8 --sbs-bandwidth-mhz 40 --scheduler ofdma-pf"
  [ant2-in80-ofdmapf]="--antenna-side 2 --indoor-share 0.8 --scheduler ofdma-pf"
)
for name in "${!CFG[@]}"; do
  for load in 0.5 1; do
    .venv/bin/python run-all-active-baseline.py $BASE ${CFG[$name]} --load $load \
      --output $OUT/$name-l$load > $OUT/$name-l$load.stdout 2>&1 &
  done
done
wait
echo "all done"

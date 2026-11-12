# v21 SINR calibration, round 2: per-UE SINR (NR diagnostics on), Always ACTIVE.
# Target (previous student's report as guide): Always ACTIVE network SINR about 20-23 dB, drop < 3% at load 1.0.
# Round 1 (calibration-v21-sinr_20261111-1220): antenna 1x1 + 80% indoor gave a per-SBS median ~28 dB but drop 10-22%.
# Levers here: more indoor UEs / heavier walls (SINR down), wider band or less traffic (capacity up).
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
OUT=results/calibration-v21-sinr2_20261112-1030
BASE="--backend nr --agents 5 --sbs 5 --ues-per-sbs 2 --steps 128 --mbs-offload
  --ue-positions layouts/v19-ue-positions.csv --ue-traffic-ref 40 --traffic-ref 5 --r-ref-mbps 26
  --sinr-min-db 30 --sinr-max-db 70 --mbs-packets-per-step 2 --mbs-capacity 20 --weights 1 2 3 2 0.2
  --fixed-action 0 --episodes 2 --seed 90000"
# (--nr-diagnostics crashes on the MBS-offload layout; per-UE SINR comes from the simulator's UE_SUMMARY lines instead.)

declare -A CFG=(
  [ant1-in60]="--antenna-side 1 --indoor-share 0.6"
  [ant1-in60-bw40]="--antenna-side 1 --indoor-share 0.6 --sbs-bandwidth-mhz 40"
  [ant1-in100]="--antenna-side 1 --indoor-share 1"
  [ant1-in100-mix]="--antenna-side 1 --indoor-share 1 --o2i-low-loss-share 0.5"
  [ant1-in80-bw40]="--antenna-side 1 --indoor-share 0.8 --sbs-bandwidth-mhz 40"
  [ant1-in80-ts05]="--antenna-side 1 --indoor-share 0.8 --traffic-scale 0.5"
  [ant2-in100-mix]="--antenna-side 2 --indoor-share 1 --o2i-low-loss-share 0.5"
)
for name in "${!CFG[@]}"; do
  for load in 0.5 1; do
    .venv/bin/python run-all-active-baseline.py $BASE ${CFG[$name]} --load $load \
      --output $OUT/$name-l$load > $OUT/$name-l$load.stdout 2>&1 &
  done
done
wait
echo "all done"

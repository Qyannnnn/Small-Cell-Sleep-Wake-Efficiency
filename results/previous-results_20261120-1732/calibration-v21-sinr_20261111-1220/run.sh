# v21 SINR calibration: Always ACTIVE on the v19/v20 network with different radio settings.
# Goal (supervisor, 10 Nov 2026): SINR mostly good-excellent (excellent >= 20 dB, good 13-20, fair 0-13, poor <= 0).
# Levers: indoor UEs (3GPP O2I building loss) and the antenna array (4x4 ideal beamforming = up to v20).
# Validation seed 90000, 2 episodes per load, loads 0.5 and 1.0. No training, no agent.
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
OUT=results/calibration-v21-sinr_20261111-1220
BASE="--backend nr --agents 5 --sbs 5 --ues-per-sbs 2 --steps 128 --mbs-offload
  --ue-positions layouts/v19-ue-positions.csv --ue-traffic-ref 40 --traffic-ref 5 --r-ref-mbps 26
  --sinr-min-db 30 --sinr-max-db 70 --mbs-packets-per-step 2 --mbs-capacity 20 --weights 1 2 3 2 0.2
  --fixed-action 0 --episodes 2 --seed 90000"

declare -A CFG=(
  [ref]=""
  [in80]="--indoor-share 0.8"
  [ant2]="--antenna-side 2"
  [ant1]="--antenna-side 1"
  [ant2-in80]="--antenna-side 2 --indoor-share 0.8"
  [ant1-in80]="--antenna-side 1 --indoor-share 0.8"
  [ant1-in80-mix]="--antenna-side 1 --indoor-share 0.8 --o2i-low-loss-share 0.5"
)
for name in "${!CFG[@]}"; do
  for load in 0.5 1; do
    .venv/bin/python run-all-active-baseline.py $BASE ${CFG[$name]} --load $load \
      --output $OUT/$name-l$load > $OUT/$name-l$load.stdout 2>&1 &
  done
done
wait
echo "all done"

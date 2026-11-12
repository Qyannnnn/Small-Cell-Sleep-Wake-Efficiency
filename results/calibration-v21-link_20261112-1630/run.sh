# v21 link test: can link-layer settings stop the weak users from losing packets?
# Diagnosis (diag-v21-weak-users_20261112-1555/analysis.txt): block error 20-75% (target ~10%) because interference from
# neighbour SBS is bursty; after 3 HARQ retries RLC UM gives the packet up. Tests (Always ACTIVE, 1x1 + 80% / 60% indoor):
#   rlcam   = RLC acknowledged mode (lost blocks re-sent by RLC)
#   shannon = Shannon AMC (different, usually more conservative MCS choice)
#   both    = both
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
OUT=results/calibration-v21-link_20261112-1630
BASE="--backend nr --agents 5 --sbs 5 --ues-per-sbs 2 --steps 128 --mbs-offload
  --ue-positions layouts/v19-ue-positions.csv --ue-traffic-ref 40 --traffic-ref 5 --r-ref-mbps 26
  --sinr-min-db 30 --sinr-max-db 70 --mbs-packets-per-step 2 --mbs-capacity 20 --weights 1 2 3 2 0.2
  --fixed-action 0 --episodes 2 --seed 90000 --antenna-side 1"
AM="--ns3-default ns3::LteEnbRrc::EpsBearerToRlcMapping=RlcAmAlways"
SH="--ns3-default ns3::NrAmc::AmcModel=ShannonModel"

declare -A CFG=(
  [in80-rlcam]="--indoor-share 0.8 $AM"
  [in80-shannon]="--indoor-share 0.8 $SH"
  [in80-both]="--indoor-share 0.8 $AM $SH"
  [in60-rlcam]="--indoor-share 0.6 $AM"
  [in60-both]="--indoor-share 0.6 $AM $SH"
)
for name in "${!CFG[@]}"; do
  for load in 0.5 1; do
    .venv/bin/python run-all-active-baseline.py $BASE ${CFG[$name]} --load $load \
      --output $OUT/$name-l$load > $OUT/$name-l$load.stdout 2>&1 &
  done
done
wait
echo "all done"

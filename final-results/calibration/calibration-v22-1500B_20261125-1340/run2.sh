# Round 2. Round 1 (traffic reference 70, ~1.06 Mbit/s per user): Always ACTIVE lost 2.4 / 2.6 / 3.2 / 2.5 / 3.6% at
# load 1.0, two seeds above the 3% rule. Try slightly less traffic per user: reference 75 (~0.99 Mbit/s) and 80
# (~0.93 Mbit/s), both still about the 1 Mbit/s user rate of [2]. Same 5 seeds, 3 episodes each.
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
OUT=results/calibration-v22-1500B_20261125-1340
for ref in 75 80; do
  for s in 90000 91000 92000 93000 95000; do
    .venv/bin/python evaluate.py --network v22 --baseline --load 1.0 --episodes 3 --seed $s \
      --set packet_size_bytes=1500 ue_traffic_ref=$ref --output $OUT/r$ref-aa-l1.0-s$s > $OUT/r$ref-aa-l1.0-s$s.stdout 2>&1 &
  done
  .venv/bin/python evaluate.py --network v22 --baseline --fixed-action 3 --load 0.3 --episodes 2 --seed 90000 \
    --set packet_size_bytes=1500 ue_traffic_ref=$ref --output $OUT/r$ref-asleep-l0.3-s90000 > $OUT/r$ref-asleep-l0.3-s90000.stdout 2>&1 &
done
wait
echo "all done"

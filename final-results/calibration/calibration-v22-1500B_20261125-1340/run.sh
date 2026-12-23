# Calibration for 1500-byte packets (25 Nov 2026, user; [29] Razzac 2023 "Packet size 1500 bytes"), 50-user v22 network.
# The packet RATE per user is cut by 1500/1200 so each user still requests ~1.05 Mbit/s at load 1.0
# (traffic reference 56 x 1.25 = 70; [2] R_min = 1 Mbit/s). Runs use the new code (evaluate.py --baseline) and the
# rebuilt simulator (packetSizeBytes option, 25 Nov 13:32).
#   repro-*  : 1200 B, the exact flags of calibration-v22-10x5 r56-aa-l0.5-s90000 -> must give the same packets
#              (proves the rebuilt simulator and new code reproduce the old network)
#   aa-*     : Always ACTIVE drop / SINR at load 1.0 on 5 seeds and load 0.5 (pass: < 3% at load 1.0 on every seed)
#   asleep-* : every SBS in SM3 at loads 0.3 / 0.5
#   sat-*    : R_ref = saturated SBS throughput (overload, same method as before) and x2 overload check
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
OUT=results/calibration-v22-1500B_20261125-1340
PY=.venv/bin/python
B1500="packet_size_bytes=1500 ue_traffic_ref=70"

run() {  # name action load seed episodes set...
  name=$1; act=$2; load=$3; seed=$4; eps=$5; shift 5
  $PY evaluate.py --network v22 --baseline --fixed-action $act --load $load --episodes $eps --seed $seed \
    --set "$@" --output $OUT/$name-l$load-s$seed > $OUT/$name-l$load-s$seed.stdout 2>&1 &
}

run repro 0 0.5 90000 3 ue_traffic_ref=56 r_ref_mbps=26 traffic_ref=5
for s in 90000 91000 92000 93000 95000; do run aa 0 1.0 $s 3 $B1500; done
run aa 0 0.5 90000 3 $B1500
for l in 0.3 0.5; do run asleep 3 $l 90000 2 $B1500; done
for s in 94000 94001 94002 94003 94004; do run sat-r5 0 2.0 $s 2 packet_size_bytes=1500 ue_traffic_ref=5; done
for s in 94000 94001 94002; do run sat-r2.5 0 2.0 $s 2 packet_size_bytes=1500 ue_traffic_ref=2.5; done
run normal-r70 0 1.0 94000 2 $B1500
wait
echo "all done"

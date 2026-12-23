# MBS offload capacity check on the FINAL network (v22, 1500 B, 10 UEs per SBS), for Appendix table C_max evidence.
# All SBSs asleep (fixed action 3 = SM3) so every packet must go to the MBS; MBS capacity 1 / 2 (final) / 10 packets per ms,
# admission queue = 10 x capacity (as the final 2 -> 20); loads 0.3 / 0.5 / 1.0; 5 seeds x 3 episodes each.
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge
OUT=results/calibration-v22-mbs-capacity_20261214
for b in 1 2 10; do for l in 0.3 0.5 1.0; do for s in 90000 91000 92000 93000 95000; do
  echo "$b $l $s"
done; done; done | xargs -P 15 -n 3 sh -c '.venv/bin/python evaluate.py --network v22 --baseline --fixed-action 3 --load $1 --episodes 3 --seed $2 \
  --set mbs_packets_per_step=$0 mbs_capacity=$(($0*10)) --output '$OUT'/b$0-l$1-s$2 > '$OUT'/b$0-l$1-s$2.stdout 2>&1'
echo all done

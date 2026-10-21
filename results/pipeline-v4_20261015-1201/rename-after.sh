#!/bin/bash
# After the v4 pipeline finishes and its evidence is collected, give the in-use folders their
# short <what>_<YYYYMMDD-HHMM> names (see results/INDEX.txt).
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge/results
until grep -q "evidence collected" chain-v4.log 2>/dev/null; do sleep 120; done
sleep 10
F=$(ls -d FYP_DFDRLASM_v4_* 2>/dev/null | tail -1)
if [ -n "$F" ]; then
  ts=${F#FYP_DFDRLASM_v4_}; ts=${ts:0:13}
  mv "$F" "final-v4-3agents_$ts"
  sed -i "s#FYP_DFDRLASM_v4_<timestamp>#$F#; s#final-v4-3agents_<timestamp>#final-v4-3agents_$ts#" INDEX.txt
fi
mv FYP_DDQN_v3_20261015-010446 final-v3-ddqn_20261015-0104
mv step1-fedavg_20261015-112845 fedavg-test_20261015-1128
mv grid_v4_20261015-165911.log grid_v4_20261015-165911/grid.log
mv grid_v4_20261015-165911 grid-v4-3agents_20261015-1659
mv chain-v4.log chain-v4/pipeline.log
echo "[$(date +%H:%M:%S)] folders renamed (results/INDEX.txt)" >> chain-v4/pipeline.log
mv chain-v4 pipeline-v4_20261015-1201
sed -i 's#^The last four are renamed automatically.*#All folders renamed.#' INDEX.txt

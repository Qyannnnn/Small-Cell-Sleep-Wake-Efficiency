#!/bin/bash
# After the chain finishes, copy every supporting piece of evidence into the final results folder:
#   ablation/fedavg-interval/  step 1 comparison table, graph, decision rule/choice, each variant's csv/graphs/verification
#   pipeline/                  chain scripts, chain log, grid log
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge/results
until grep -q "CHAIN DONE" chain-v4.log 2>/dev/null; do sleep 120; done
F=$(ls -d FYP_DFDRLASM_v4_* | tail -1)
S=step1-fedavg_20261015-112845
A=$F/ablation/fedavg-interval
mkdir -p $A $F/pipeline
cp $S/comparison.txt $S/comparison_by_seed.csv $S/comparison_summary.csv $S/fedavg_ablation.png $S/decision.json $S/make_comparison.py $A/
for v in interval1000-all interval100-hidden; do
  mkdir -p $A/$v
  cp -r $S/$v/csv $S/$v/graphs $S/$v/verification $S/$v/experiment.json $S/$v/pipeline.log $A/$v/
done
cp chain-v4.log chain-v4/chain.sh chain-v4/decide_fedavg.py chain-v4/final_reuse.py chain-v4/collect-evidence.sh $F/pipeline/
G=$(ls -d grid_v4_* | grep -v '\.log$' | tail -1)
cp $G.log $F/pipeline/grid.log 2>/dev/null
echo "[$(date +%H:%M:%S)] evidence collected into $F" >> chain-v4.log

#!/bin/bash
# Copy the analysis scripts of the 1200-byte calibration (offered_rate.py adapted to 1500-byte packets), run the
# calibration and check every run.
cd ~/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge || exit 1
C=results/calibration-v22-10x5_20261124-1243
D=results/calibration-v22-1500B_20261125-1340
cp $C/summary.py $C/check.py $D/
sed -e 's/1200 \* 8/1500 * 8/' -e 's/1200-byte/1500-byte/' \
    -e "s/CASES = .*/CASES = [('70 (1500 B)', 'aa-l1.0-s*')]/" $C/offered_rate.py > $D/offered_rate.py
bash $D/run.sh > $D/run.out 2>&1
tail -1 $D/run.out
python3 $D/check.py

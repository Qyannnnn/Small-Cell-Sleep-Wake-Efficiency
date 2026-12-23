# Offered traffic per user at load 1.0 for each traffic reference tried (rounds 1-3), from the measured arrivals:
# arrivals = new packets per SBS per 1 ms step (steps.csv), 1500-byte packets, 10 users per SBS.
#   Mbit/s per SBS  = mean arrivals x 1200 x 8 bit / 1 ms
#   Mbit/s per user = that / 10
# For comparison: [2] Amine 2022 uses a user rate requirement R_min = 1 Mbit/s.
# Usage: python3 offered_rate.py   (writes offered_rate.txt next to this file)
import csv
import glob
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = [('70 (1500 B)', 'aa-l1.0-s*')]

out = ['traffic ref  runs  arrivals/SBS/ms  Mbit/s per SBS  Mbit/s per user']
for ref, pattern in CASES:
    runs = [d for d in glob.glob(os.path.join(HERE, pattern)) if os.path.isdir(d)]
    arr = [float(r['arrivals']) for d in runs for r in csv.DictReader(open(os.path.join(d, 'steps.csv')))
           if r['arrivals'] not in ('', None)]
    m = st.mean(arr)
    sbs = m * 1500 * 8 / 1e-3 / 1e6
    out.append(f'{ref:>11s}  {len(runs):4d}  {m:15.2f}  {sbs:14.1f}  {sbs / 10:15.2f}')

open(os.path.join(HERE, 'offered_rate.txt'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))

# lambda_max for the chosen setting (1500 B, traffic reference 75): p99 of new packets per SBS per step at load 1.0,
# and the offered rate per user. Usage: python3 p99.py   (appends to round2.txt)
import csv
import glob
import os

HERE = os.path.dirname(os.path.abspath(__file__))
arr = sorted(float(r['arrivals']) for d in glob.glob(os.path.join(HERE, 'r75-aa-l1.0-s*')) if os.path.isdir(d)
             for r in csv.DictReader(open(os.path.join(d, 'steps.csv'))) if r['arrivals'])
mean = sum(arr) / len(arr)
line = (f'reference 75 at load 1.0: arrivals per SBS per step mean {mean:.3f}, p99 {arr[int(0.99 * (len(arr) - 1))]:.0f}; '
        f'offered {mean * 1500 * 8 / 1e-3 / 1e6 / 10:.2f} Mbit/s per user')
open(os.path.join(HERE, 'round2.txt'), 'a').write(line + '\n')
print(line)

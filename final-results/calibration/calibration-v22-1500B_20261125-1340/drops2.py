# Round 2 summary: Always ACTIVE drop at load 1.0 per seed and all-asleep drop at load 0.3, for traffic references
# 75 and 80 (1500-byte packets). Usage: python3 drops2.py   (writes round2.txt)
import csv
import glob
import os

HERE = os.path.dirname(os.path.abspath(__file__))
out = []
for ref in ('75', '80'):
    line = f'reference {ref}:'
    for d in sorted(glob.glob(os.path.join(HERE, f'r{ref}-*'))):
        if not os.path.isdir(d):
            continue
        r = list(csv.DictReader(open(os.path.join(d, 'episodes.csv'))))
        x = sum(int(e['dropped_packets']) for e in r)
        y = sum(int(e['delivered_packets']) for e in r)
        line += f'  {os.path.basename(d)[len(ref) + 2:]} {100 * x / max(1, x + y):.2f}%'
    out.append(line)
open(os.path.join(HERE, 'round2.txt'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))

"""The 150 test seeds grouped by their load: where do drops above 5% and the reward differences come from?
Reads csv/test_seed_metrics.csv; writes by_load.txt."""
import csv, statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / 'csv' / 'test_seed_metrics.csv')))
BINS = [(.1, .25), (.25, .4), (.4, .55), (.55, .7), (.7, .85), (.85, 1.0001)]
M = ['fed-ddqn', 'fed-ppo', 'fed-qlearning', 'ind-ddqn', 'always-active']
per = defaultdict(lambda: defaultdict(list))  # method -> test seed -> rows (one per trained model)
load = {}
for r in rows:
    per[r['method']][int(r['test_seed'])].append(r); load[int(r['test_seed'])] = float(r['load'])
base = {t: float(v[0]['sbs_power_w']) for t, v in per['always-active'].items()}
out = ['150 test seeds grouped by load (each value: mean over the test seeds in the group of the mean over the 5 trained models)', '']
out.append(f"{'load':10s}" + ''.join(f'{f"{a:.2f}-{min(b, 1):.2f}":>12s}' for a, b in BINS))
out.append(f"{'test seeds':10s}" + ''.join(f'{sum(a <= l < b for l in load.values()):12d}' for a, b in BINS))
for key, lab, fmt in [('drop_pct', 'drop %', '{:12.2f}'), ('saving', 'saving %', '{:12.1f}'), ('reward_cp2', 'reward', '{:12.3f}'), ('over5', 'seeds >5%', '{:12.0f}')]:
    out.append(f'-- {lab}')
    for m in M:
        cells = []
        for a, b in BINS:
            ts = [t for t, l in load.items() if a <= l < b]
            if key == 'saving':
                v = [100 * (1 - st.mean(float(r['sbs_power_w']) for r in per[m][t]) / base[t]) for t in ts]
                cells.append(fmt.format(st.mean(v)))
            elif key == 'over5':
                cells.append(fmt.format(sum(st.mean(float(r['drop_pct']) for r in per[m][t]) > 5 for t in ts)))
            else:
                cells.append(fmt.format(st.mean(st.mean(float(r[key]) for r in per[m][t]) for t in ts)))
        out.append(f'{m:14s}' + ''.join(cells)[2:] if False else f'{m:10s}' + ''.join(cells))
txt = '\n'.join(out); print(txt); (HERE / 'by_load.txt').write_text(txt + '\n')

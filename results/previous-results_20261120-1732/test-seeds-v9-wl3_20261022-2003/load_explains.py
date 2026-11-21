"""How much of the test-seed to test-seed variation is just the load of that test seed?
For each method and metric: R² of a quadratic fit of the metric on the test seed's load (1 = the load explains
everything), and the spread left after removing the load effect. Also the same for always ACTIVE, which has no
learning at all. Reads csv/test_seed_metrics.csv; writes load_explains.txt."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / 'csv' / 'test_seed_metrics.csv')))
per = defaultdict(lambda: defaultdict(list))
load = {}
for r in rows:
    per[r['method']][int(r['test_seed'])].append(r); load[int(r['test_seed'])] = float(r['load'])
ts = sorted(load); L = np.array([load[t] for t in ts])
base_p = np.array([float(per['always-active'][t][0]['sbs_power_w']) for t in ts])
M = ['fed-ddqn', 'fed-ppo', 'fed-qlearning', 'ind-ddqn', 'always-active']
MET = [('sbs_power_w', 'SBS power W'), ('saving', 'saving % vs always ACTIVE'), ('sinr_db', 'SINR dB'), ('drop_pct', 'drop %'),
       ('delay_ms', 'delay ms'), ('reward_cp2', 'reward')]
out = ['Share of the up-and-down across the 150 test seeds explained by the load of each test seed',
       '(R² of a quadratic fit on load; sd = spread over test seeds; sd after = spread left once the load effect is removed)', '']
out.append(f"{'metric':26s}" + ''.join(f'{m:>27s}' for m in M))
for k, lab in MET:
    cells = []
    for m in M:
        if k == 'saving':
            y = 100 * (1 - np.array([np.mean([float(r['sbs_power_w']) for r in per[m][t]]) for t in ts]) / base_p)
        else:
            y = np.array([np.nanmean([float(r[k]) for r in per[m][t]]) for t in ts])
        if np.nanstd(y) < 1e-12:
            cells.append(f'{"(constant)":>27s}'); continue
        c = np.polyfit(L, y, 2); res = y - np.polyval(c, L)
        r2 = 1 - np.var(res) / np.var(y)
        cells.append(f'{f"R² {r2:4.2f} sd {np.std(y):6.2f}->{np.std(res):5.2f}":>27s}')
    out.append(f'{lab:26s}' + ''.join(cells))
txt = '\n'.join(out); print(txt); (HERE / 'load_explains.txt').write_text(txt + '\n')

"""Side-by-side v5 (3 seeds, Milan 6+10 Nov) vs v6 (5 seeds, Milan 4-10 Nov) from both runs' csv/ tables.
Usage: python3 analysis/compare_v5_v6.py   (from this folder; writes analysis/compare_v5_v6.csv and .txt)"""
import csv, os

HERE = os.path.dirname(os.path.abspath(__file__))
V6 = os.path.join(HERE, '..')
V5 = os.path.join(HERE, '..', '..', 'final-v5-3agents-qos_20261016-2030')
METHODS = ['fed-ddqn', 'fed-ppo', 'fed-qlearning', 'ind-ddqn']
SCEN = ['0.1', '0.3', '0.5', '1', '1.5', '2', 'milan-2013-11-06', 'milan-2013-11-10']


def load(run, name, key):
    return {tuple(r[k] for k in key): r for r in csv.DictReader(open(os.path.join(run, 'csv', name)))}


ov5, ov6 = (load(r, 'comparison_overview.csv', ['method']) for r in (V5, V6))
bl5, bl6 = (load(r, 'comparison_by_load.csv', ['method', 'load']) for r in (V5, V6))
rows, out = [], []
out.append('Overview (loads 0.1-1.0 for saving/drop; Milan = mean over the run\'s test days)')
out.append(f'{"method":14s} {"metric":12s} {"v5":>8s} {"v6":>8s}')
for m in METHODS:
    for k, lbl in [('saving', 'saving %'), ('drop', 'drop %'), ('worst_drop', 'worst %'), ('loads_ok', 'loads ok'),
                   ('sw', 'switches/s'), ('m_saving', 'Milan sav %'), ('m_drop', 'Milan drop %')]:
        a, b = float(ov5[(m,)][k]), float(ov6[(m,)][k])
        rows.append(dict(table='overview', method=m, metric=k, v5=round(a, 3), v6=round(b, 3)))
        out.append(f'{m:14s} {lbl:12s} {a:8.2f} {b:8.2f}')
out.append('\nPer scenario (same scenarios in both runs): saving % / mean drop %')
for m in METHODS:
    for s in SCEN:
        a, b = bl5[(m, s)], bl6[(m, s)]
        rows.append(dict(table='by_load', method=m, metric=s, v5=f'{a["energy_saving_pct"]}/{a["drop_pct_mean"]}',
                         v6=f'{b["energy_saving_pct"]}/{b["drop_pct_mean"]}'))
        out.append(f'{m:14s} {s:18s} {float(a["energy_saving_pct"]):6.1f}/{float(a["drop_pct_mean"]):5.2f}   '
                   f'{float(b["energy_saving_pct"]):6.1f}/{float(b["drop_pct_mean"]):5.2f}')
with open(os.path.join(HERE, 'compare_v5_v6.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
open(os.path.join(HERE, 'compare_v5_v6.txt'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))

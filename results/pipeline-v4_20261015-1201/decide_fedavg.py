"""Step 1 decision: pick the FedAvg setting for DF-DRL-ASM.

Rule (fixed before seeing the results): lowest worst-seed packet drop rate at loads 0.1/0.3/0.5/1.0
(the sleep-trap problem); candidates within 1 percentage point of the best are tied and the one with
the lower mean SBS power wins. v3's CP2 setting (every 100 steps, all layers) is a candidate too.
Usage: decide_fedavg.py STEP1_DIR V3_DIR  -> prints JSON, writes STEP1_DIR/decision.json
"""
import csv, json, sys
from pathlib import Path

step1, v3 = Path(sys.argv[1]), Path(sys.argv[2])
LOW = ['0.1', '0.3', '0.5', '1']
cands = [dict(name='interval100-all (v3, CP2 default)', interval='100', scope='all', csv=v3 / 'csv/evaluation_by_seed.csv',
              method='federated', prefix=str(v3 / 'training/federated'))]
for d in sorted(step1.iterdir()):
    if d.is_dir() and (d / 'csv/evaluation_by_seed.csv').exists():
        interval, scope = d.name.removeprefix('interval').split('-')
        cands.append(dict(name=d.name, interval=interval, scope=scope, csv=d / 'csv/evaluation_by_seed.csv', method='fed-ddqn',
                          prefix=str(d / 'training/fed-ddqn')))
for c in cands:
    rows = [r for r in csv.DictReader(open(c['csv'])) if r['method'] == c['method'] and r['load'] in LOW]
    c['seeds'] = len({r['seed'] for r in rows})
    c['worst_drop_pct'] = max(100 * float(r['drop_rate']) for r in rows)
    c['mean_drop_pct'] = sum(100 * float(r['drop_rate']) for r in rows) / len(rows)
    c['mean_power_w'] = sum(float(r['sbs_power_w']) for r in rows) / len(rows)
    c['csv'] = str(c['csv'])
best_drop = min(c['worst_drop_pct'] for c in cands)
tied = [c for c in cands if c['worst_drop_pct'] <= best_drop + 1.0]
choice = min(tied, key=lambda c: c['mean_power_w'])
out = dict(rule=__doc__.split('\n\n')[1], candidates=cands, choice=choice)
(step1 / 'decision.json').write_text(json.dumps(out, indent=2))
for c in cands:
    print(f"{c['name']:36s} seeds {c['seeds']} worst drop {c['worst_drop_pct']:5.1f}%  mean drop {c['mean_drop_pct']:4.1f}%  power {c['mean_power_w']:5.2f} W")
print('CHOICE', choice['interval'], choice['scope'], choice['prefix'], choice['name'])

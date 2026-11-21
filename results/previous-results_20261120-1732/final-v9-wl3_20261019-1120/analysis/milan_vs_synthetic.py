"""Why independent DDQN looks better on Milan than on the synthetic test: Milan slots grouped by their mean load,
per method (and per seed for independent DDQN). Reads csv/milan_by_slot.csv and csv/evaluation_by_seed.csv;
writes analysis/milan_vs_synthetic.txt."""
import csv, statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINS = [(0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .6), (.6, 2.1)]
M = ['fed-ddqn', 'ind-ddqn', 'fed-ppo', 'always-active']
sl = list(csv.DictReader(open(ROOT / 'csv' / 'milan_by_slot.csv')))
aa = {r['time']: float(r['sbs_power_w']) for r in sl if r['method'] == 'always-active'}  # by clock time: slot numbers differ between trace files
out = ['Milan week: 10-minute slots grouped by mean load over the 7 SBSs (mean over 5 seeds and all slots in the group)', '']
n_slots = defaultdict(int)
for r in sl:
    if r['method'] == 'always-active':
        n_slots[next(i for i, (a, b) in enumerate(BINS) if a <= float(r['mean_load']) < b)] += 1
tot = sum(n_slots.values())
out.append(f"{'mean load':12s}" + ''.join(f'{f"{a}-{b if b < 2 else 2}":>14s}' for a, b in BINS))
out.append(f"{'share of week':12s}" + ''.join(f'{100 * n_slots[i] / tot:13.0f}%' for i in range(len(BINS))))
for metric, key, scale in [('drop %', 'drop_rate', 100), ('saving %', None, 1), ('reward', 'reward', 1)]:
    out.append(f'-- {metric}')
    for m in M:
        cells = []
        for i, (a, b) in enumerate(BINS):
            rs = [r for r in sl if r['method'] == m and a <= float(r['mean_load']) < b]
            if key:
                v = [scale * float(r[key]) for r in rs]
            else:
                v = [100 * (1 - float(r['sbs_power_w']) / aa[r['time']]) for r in rs]
            cells.append(f'{st.mean(v):14.2f}' if v else f'{"-":>14s}')
        out.append(f'{m:12s}' + ''.join(cells))
out += ['', '-- independent DDQN drop % per seed in each load group (seeds 20013 and 40013 collapse on the synthetic test)']
for s in sorted({r['seed'] for r in sl if r['method'] == 'ind-ddqn'}):
    cells = []
    for a, b in BINS:
        v = [100 * float(r['drop_rate']) for r in sl if r['method'] == 'ind-ddqn' and r['seed'] == s and a <= float(r['mean_load']) < b]
        cells.append(f'{st.mean(v):14.2f}' if v else f'{"-":>14s}')
    out.append(f'seed {s:7s}' + ''.join(cells))
ev = list(csv.DictReader(open(ROOT / 'csv' / 'evaluation_by_seed.csv')))
out += ['', '-- same seeds on the synthetic test (all 7 SBSs at the same load for the whole episode): drop %']
out.append(f"{'':12s}" + ''.join(f'{"load " + l:>12s}' for l in ['0.1', '0.3', '0.5', '1']))
for s in ['20013', '40013']:
    out.append(f'seed {s:7s}' + ''.join(f"{100 * float(r['drop_rate']):12.2f}" for l in ['0.1', '0.3', '0.5', '1']
                                          for r in ev if r['method'] == 'ind-ddqn' and r['seed'] == s and r['load'] == l))
txt = '\n'.join(out); print(txt)
(ROOT / 'analysis' / 'milan_vs_synthetic.txt').write_text(txt + '\n')

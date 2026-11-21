"""Per-seed spread of the headline numbers (loads 0.1-1.0 and the Milan week), v6 (5 seeds) and v7 (PPO, w_L 2).
Usage: python3 analysis/seed_spread.py   (from this folder; writes analysis/seed_spread.txt)"""
import csv, os, statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = {'v6': os.path.join(HERE, '..'), 'v7': os.path.join(HERE, '..', '..', 'final-v7-ppo-lowwl_20261017-0223')}
LOW = ('0.1', '0.3', '0.5', '1')
out = []


def say(s=''):
    print(s); out.append(s)


def table(run):
    ev = list(csv.DictReader(open(os.path.join(run, 'csv/evaluation_by_seed.csv'))))
    base = {r['load']: float(r['sbs_power_w']) for r in ev if r['method'] == 'always-active'}
    mi = list(csv.DictReader(open(os.path.join(run, 'csv/milan_by_seed.csv'))))
    per = defaultdict(lambda: defaultdict(list))
    for r in ev:
        if r['method'] != 'always-active' and r['load'] in LOW:
            per[r['method']][r['seed']].append((100 * (1 - float(r['sbs_power_w']) / base[r['load']]), 100 * float(r['drop_rate'])))
    mil = defaultdict(lambda: defaultdict(list))
    for r in mi:
        if r['method'] != 'always-active':
            mil[r['method']][r['seed']].append((float(r['sbs_energy_saving_pct']), 100 * float(r['drop_rate'])))
    return per, mil


say('Per training seed: mean over loads 0.1-1.0 (saving %, drop %, worst load drop %) and over the 7 Milan days (saving %, drop %)')
for tag, run in RUNS.items():
    per, mil = table(run)
    for m in sorted(per):
        say(f'\n{tag} {m}')
        rows = []
        for s in sorted(per[m], key=int):
            v = per[m][s]; w = mil[m][s]
            row = (st.mean(x[0] for x in v), st.mean(x[1] for x in v), max(x[1] for x in v), st.mean(x[0] for x in w), st.mean(x[1] for x in w))
            rows.append(row)
            say(f'  seed {s:>5}: saving {row[0]:5.1f}  drop {row[1]:4.1f}  worst {row[2]:5.1f} | Milan saving {row[3]:5.1f}  drop {row[4]:4.2f}')
        cols = list(zip(*rows))
        say('  mean ± sd : saving {:.1f} ± {:.1f}  drop {:.1f} ± {:.1f}  worst {:.1f} ± {:.1f} | Milan saving {:.1f} ± {:.1f}  drop {:.2f} ± {:.2f}'.format(
            *[f(c) for c in cols for f in (st.mean, st.stdev)]))
open(os.path.join(HERE, 'seed_spread.txt'), 'w').write('\n'.join(out) + '\n')

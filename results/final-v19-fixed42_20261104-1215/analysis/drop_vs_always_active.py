"""v19: why Federated DDQN drops FEWER packets than Always ACTIVE on the 150 random-load test seeds (0.51% vs 1.42%).

Checks, per SBS (0-4 = 10/10/10/7/5 users):
  - drops split into queue overflow and expiry (packet waited > 50 ms), from steps.csv;
  - how many packets the MBS delivered for that SBS (summary.json simulation_totals / mbs), Always ACTIVE never uses it;
  - SINR while serving (sleeping neighbours = less interference).
Drops and deliveries made by the MBS are booked to the packet's own SBS (nr-training-controller.h), so the
network drop % already includes them. Writes analysis/drop_vs_always_active.txt.
Usage: python3 analysis/drop_vs_always_active.py  (from the run folder)"""
import csv, json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT.parent / 'test-seeds-v19_20261104-1215' / 'evaluation'
RUNS = {'always-active': ['always-active'], 'fed-ddqn': [f'fed-ddqn-seed{s}' for s in (13, 10013, 20013, 30013, 40013)]}


# ---- per SBS totals over all test seeds (and all 5 models for DDQN) ----
# arrivals, delivered, overflow, expiry from steps.csv; SINR = mean over serving steps; asleep = share of steps not ACTIVE.
def per_sbs(names):
    t = defaultdict(lambda: defaultdict(float))
    for n in names:
        with open(EVAL / n / 'steps.csv') as f:
            for r in csv.DictReader(f):
                a = t[int(r['agent'])]
                for k in ('arrivals', 'delivered_packets', 'overflow', 'expiry', 'drops'):
                    a[k] += float(r[k] or 0)
                a['steps'] += 1
                a['asleep'] += r['action'] != '0'
                if r['sinr_db'] not in ('', None) and float(r['sinr_samples'] or 0) > 0:
                    a['sinr'] += float(r['sinr_db'])
                    a['sinr_n'] += 1
    return t


# ---- MBS share: packets the MBS delivered for the SBSs (all SBSs together) ----
def mbs_delivered(names):
    d, tot = 0, 0
    for n in names:
        for e in json.loads((EVAL / n / 'summary.json').read_text())['episodes']:
            d += e['mbs'].get('delivered', 0)
    return d


lines = ['v19 random-load test (150 test seeds, load U(0.1, 1)). Totals over all test seeds; Federated DDQN = all 5 models.',
         'drop % = (overflow + expiry) / (delivered + dropped); MBS-delivered and MBS-expired packets are booked to their own SBS.', '']
summary = {}
for m, names in RUNS.items():
    t = per_sbs(names)
    mbs = mbs_delivered(names)
    lines.append(f'== {m}')
    lines.append(f"{'SBS':>4} {'users':>5} {'arrivals':>9} {'drop %':>7} {'overflow':>9} {'expiry':>7} {'asleep %':>9} {'SINR dB':>8}")
    users = [10, 10, 10, 7, 5]
    tot = defaultdict(float)
    for i in sorted(t):
        a = t[i]
        dropped = a['overflow'] + a['expiry']
        lines.append(f"{i:>4} {users[i]:>5} {a['arrivals']:9.0f} {100 * dropped / max(1, a['delivered_packets'] + dropped):7.2f} "
                     f"{a['overflow']:9.0f} {a['expiry']:7.0f} {100 * a['asleep'] / a['steps']:9.1f} {a['sinr'] / max(1, a['sinr_n']):8.1f}")
        for k in a:
            tot[k] += a[k]
    dropped = tot['overflow'] + tot['expiry']
    summary[m] = dict(drop=100 * dropped / (tot['delivered_packets'] + dropped), overflow=tot['overflow'], expiry=tot['expiry'],
                      mbs_share=100 * mbs / max(1, tot['delivered_packets']), delivered=tot['delivered_packets'])
    lines.append(f"  all: drop {summary[m]['drop']:.2f}%  overflow {tot['overflow']:.0f}  expiry {tot['expiry']:.0f}  "
                 f"MBS delivered {mbs} packets = {summary[m]['mbs_share']:.1f}% of all delivered")
    lines.append('')

(ROOT / 'analysis' / 'drop_vs_always_active.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))

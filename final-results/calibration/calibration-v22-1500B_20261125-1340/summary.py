# Summarise the v22 calibration (run.sh): 10 users on every SBS.
# Per run folder: episodes.csv (one row per SBS per episode) and steps.csv (one row per SBS per 1 ms step).
#   drop %          = dropped / (delivered + dropped) over all SBSs and episodes
#   network SINR    = mean served SINR over served users (sum served_sinr_db * served_ues / sum served_ues, per step),
#                     then averaged over steps; SINR classes: excellent >= 20, good 13-20, fair 0-13, poor < 0 dB
#   R_ref           = mean delivered SBS throughput (Mbps) in the saturated runs (same method as r-ref-v21)
#   state scales    = p1 / p5 / p50 / p95 / p99 of the per-SBS state SINR (dB) and p99 of arrivals per step at load 1
# Usage: python3 summary.py [prefix]   (round 1: no prefix -> summary.txt; round 2: r48- -> summary-r48.txt)
import csv
import glob
import os
import statistics as st
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PRE = sys.argv[1] if len(sys.argv) > 1 else ''


def episodes(folder):
    return list(csv.DictReader(open(os.path.join(folder, 'episodes.csv'))))


def steps(folder):
    return list(csv.DictReader(open(os.path.join(folder, 'steps.csv'))))


def drop_pct(rows):
    d = sum(float(r['dropped_packets']) for r in rows)
    ok = sum(float(r['delivered_packets']) for r in rows)
    return 100 * d / max(1, d + ok)


def network_sinr(srows):
    by = {}
    for r in srows:
        if r['served_sinr_db'] in ('', None) or not r['served_ues'] or int(r['served_ues']) == 0:
            continue
        k = (r['episode'], r['step'])
        a = by.setdefault(k, [0.0, 0])
        a[0] += float(r['served_sinr_db']) * int(r['served_ues'])
        a[1] += int(r['served_ues'])
    return st.mean(v[0] / v[1] for v in by.values()) if by else float('nan')


def folders(pattern):
    return sorted(f for f in glob.glob(os.path.join(HERE, pattern)) if os.path.isdir(f))


out = []


# ---- 1. Always ACTIVE and all asleep: drop and network SINR per load / seed ----

for tag, title in ((PRE + 'aa', 'Always ACTIVE'), (PRE + 'asleep', 'All SBSs asleep (SM3, all traffic to the MBS)')):
    out.append(f'== {title}')
    out.append('run                      drop %   network served SINR (dB)')
    for f in folders(f'{tag}-l*'):
        out.append(f'{os.path.basename(f):24s} {drop_pct(episodes(f)):6.2f}   {network_sinr(steps(f)):6.1f}')
    out.append('')


# ---- 2. SINR classes of the users under Always ACTIVE (per-SBS state SINR, every step) ----

state = []
for f in folders(PRE + 'aa-l*'):
    state += [float(r['sinr_db']) for r in steps(f) if r['sinr_db'] not in ('', None)]
state = np.array(state)
if state.size:
    cls = [(state >= 20).mean(), ((state >= 13) & (state < 20)).mean(), ((state >= 0) & (state < 13)).mean(), (state < 0).mean()]
    out.append('== Per-SBS state SINR under Always ACTIVE (all loads): p1 / p5 / p50 / p95 / p99 = '
               + ' / '.join(f'{np.percentile(state, p):.1f}' for p in (1, 5, 50, 95, 99)) + ' dB')
    out.append('   share of steps: excellent {:.0%}, good {:.0%}, fair {:.0%}, poor {:.0%}'.format(*cls))
    out.append('')


# ---- 3. arrivals per step at load 1 (lambda_max reference) ----

arr = []
for f in folders(PRE + 'aa-l1.0-s*'):
    arr += [float(r['arrivals']) for r in steps(f) if r['arrivals'] not in ('', None)]
if arr:
    out.append(f'== Arrivals per SBS per step at load 1.0: mean {np.mean(arr):.2f}, p99 {np.percentile(arr, 99):.1f}')
    out.append('')


# ---- 4. R_ref: saturated SBS throughput ----

out.append('== R_ref (delivered throughput per SBS, Mbps)')
out.append('case            runs  mean   per SBS (1..5)                  drop %')
for tag in (('r48-normal-l1.0',) if PRE else ('sat-r5', 'sat-r2.5', 'normal-r40-l1.0', 'normal-r40-l2.0')):
    runs = folders(f'{tag}*')
    rows = [r for f in runs for r in episodes(f)]
    if not rows:
        continue
    per = {}
    for r in rows:
        per.setdefault(int(r['agent']), []).append(float(r['throughput_mbps']))
    sbs = [st.mean(per[k]) for k in sorted(per)]
    out.append(f'{tag:15s} {len(runs):4d}  {st.mean(sbs):5.1f}  ' + ' '.join(f'{x:5.1f}' for x in sbs)
               + f'     {drop_pct(rows):5.1f}')

open(os.path.join(HERE, 'summary-' + PRE.rstrip('-') + '.txt' if PRE else 'summary.txt'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))

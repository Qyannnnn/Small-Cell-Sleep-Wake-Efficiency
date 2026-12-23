# Results of the 1500-byte calibration (run.sh):
#   1. reproducibility: repro-l0.5-s90000 (rebuilt simulator + new code, 1200 B) vs r56-aa-l0.5-s90000 of the
#      1200-byte calibration (old simulator + old script), packet columns of every step must be identical;
#   2. Always ACTIVE drop / SINR, all-asleep drop, R_ref (saturated throughput), arrivals p99 at load 1.0.
# Usage: python3 analyse.py   (writes analysis.txt next to this file)
import csv
import glob
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.join(HERE, '..', 'calibration-1200B', 'r56-aa-l0.5-s90000')   # earlier 1200-byte calibration (not shipped)
COLS = ['episode', 'step', 'agent', 'delivered_packets', 'arrivals', 'drops', 'waiting', 'served_sinr_db', 'sinr_db']
out = []


def rows(d, f):
    return list(csv.DictReader(open(os.path.join(d, f))))


# ---- 1. reproducibility ----

a, b = rows(OLD, 'steps.csv'), rows(os.path.join(HERE, 'repro-l0.5-s90000'), 'steps.csv')
diff = next((f'row {k} {c}: {x[c]} vs {y[c]}' for k, (x, y) in enumerate(zip(a, b)) for c in COLS if x[c] != y[c]), None)
out.append(f'reproducibility (1200 B, rebuilt simulator, new code) vs 24 Nov calibration: {len(a)} vs {len(b)} rows, '
           + ('IDENTICAL packet columns' if diff is None and len(a) == len(b) else f'DIFFERENT ({diff})'))
out.append('')


# ---- 2. 1500-byte network ----

def drop(d):
    r = rows(d, 'episodes.csv')
    x = sum(int(e['dropped_packets']) for e in r)
    return 100 * x / max(1, x + sum(int(e['delivered_packets']) for e in r))


def sinr(d):
    by = {}
    for r in rows(d, 'steps.csv'):
        if r['served_sinr_db'] and r['served_ues'] and int(r['served_ues']):
            k = (r['episode'], r['step'])
            v = by.setdefault(k, [0.0, 0])
            v[0] += float(r['served_sinr_db']) * int(r['served_ues'])
            v[1] += int(r['served_ues'])
    return st.mean(v[0] / v[1] for v in by.values())


out.append('run                      drop %   network served SINR (dB)')
for d in sorted(glob.glob(os.path.join(HERE, '*-l*-s*'))):
    if os.path.isdir(d) and not os.path.basename(d).startswith(('sat', 'repro')):
        out.append(f'{os.path.basename(d):24s} {drop(d):6.2f}   {sinr(d):6.1f}')
out.append('')

arr = [float(r['arrivals']) for d in glob.glob(os.path.join(HERE, 'aa-l1.0-s*')) if os.path.isdir(d)
       for r in rows(d, 'steps.csv') if r['arrivals']]
arr.sort()
out.append(f'arrivals per SBS per step at load 1.0: mean {st.mean(arr):.2f}, p99 {arr[int(0.99 * (len(arr) - 1))]:.1f} '
           f'-> per user {st.mean(arr) * 1500 * 8 / 1e-3 / 1e6 / 10:.2f} Mbit/s')
for tag in ('sat-r5', 'sat-r2.5', 'normal-r70'):
    runs = [d for d in glob.glob(os.path.join(HERE, f'{tag}-l*')) if os.path.isdir(d)]
    per = {}
    for d in runs:
        for r in rows(d, 'episodes.csv'):
            per.setdefault(int(r['agent']), []).append(float(r['throughput_mbps']))
    if per:
        sbs = [st.mean(per[k]) for k in sorted(per)]
        out.append(f'{tag:11s} runs {len(runs)}  throughput per SBS {st.mean(sbs):5.1f} Mbit/s  ('
                   + ' '.join(f'{x:4.1f}' for x in sbs) + ')')
open(os.path.join(HERE, 'analysis.txt'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))

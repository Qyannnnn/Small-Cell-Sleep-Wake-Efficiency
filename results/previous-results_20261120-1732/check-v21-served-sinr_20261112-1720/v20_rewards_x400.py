# v20 rewards x400 (proposal 2 keeps the CP2 balance, so its reward is about the CP2 reward x 400).
import csv, glob
import numpy as np
rows = list(csv.DictReader(open('results/final-v20-fair_20261108-2312/csv/reward_table.csv')))
for r in rows:
    print('  ' + '  '.join(f'{k}={float(v)*400:.0f}' if k != list(r)[0] and v not in ('', '-', None) else f'{k}={v}' for k, v in r.items()))
# Training curve range: 25-episode moving average of the per-episode mean reward (all SBSs), per training run.
print('training curve (25-ep moving avg) min / max x400:')
for f in sorted(glob.glob('results/final-v20-fair_20261108-2312/**/episodes.csv', recursive=True)):
    if 'train' not in f: continue
    ep = {}
    for r in csv.DictReader(open(f)): ep.setdefault(int(r['episode']), []).append(float(r['mean_reward']))
    y = np.array([np.mean(ep[k]) for k in sorted(ep)])
    if len(y) < 50: continue
    m = np.convolve(y, np.ones(25) / 25, 'valid') * 400
    print(f'  {f.split("final-v20-fair_20261108-2312/")[1][:70]:70s} {m.min():6.0f} {m.max():6.0f}')

# How much of the Milan reward up-and-down follows the traffic load? Correlation of reward with load per method,
# and the reward at night (load < 0.1) vs at the daily peak (load > 0.4).
import csv, sys
from collections import defaultdict
import numpy as np

rows = list(csv.DictReader(open(sys.argv[1])))
by = defaultdict(lambda: defaultdict(list))
for r in rows:
    by[r['method']][int(r['week_episode'])].append((float(r['milan_load']), float(r['reward_w'])))
for m, eps in by.items():
    load = np.array([v[0][0] for _, v in sorted(eps.items())])
    rew = np.array([np.mean([x[1] for x in v]) for _, v in sorted(eps.items())])
    c = np.corrcoef(load, rew)[0, 1]
    print(f'{m:14s} corr(reward, load) = {c:+.2f}   night (load<0.1) {rew[load < .1].mean():.3f}   peak (load>0.4) {rew[load > .4].mean():.3f}')

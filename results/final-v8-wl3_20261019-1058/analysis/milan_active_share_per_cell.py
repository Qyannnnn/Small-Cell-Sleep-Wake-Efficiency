import csv
from collections import defaultdict
E = '/home/saman/ns-allinone-3.40/ns-3.40/scratch/fyp-gym-bridge/results/final-v8-wl3_20261019-1058/evaluation/'
for m in ('fed-ddqn', 'fed-ppo'):
    for seed in ('13', '10013', '20013', '30013', '40013'):
        act = defaultdict(lambda: [0, 0]); load = defaultdict(list)
        for r in csv.DictReader(open(f'{E}{m}-seed{seed}-lmilan-2013-11-06/episodes.csv')):
            act[r['agent']][0] += int(r['action_active']); act[r['agent']][1] += int(r['steps']); load[r['agent']].append(float(r['sbs_load']))
        print(m, 'seed', seed.rjust(5), 'ACTIVE % per cell 0-6:',
              ' '.join(f'{100 * a / n:5.1f}' for _, (a, n) in sorted(act.items())))
print('mean Milan load per cell 0-6:', ' '.join(f'{sum(v) / len(v):.3f}' for _, v in sorted(load.items())))

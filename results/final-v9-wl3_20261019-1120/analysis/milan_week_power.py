"""Compact Milan figure: SBS power over the day, averaged over the 7 test days and the 5 training seeds.
Reads csv/milan_by_slot.csv; writes graphs/15e_milan_week_power.png and analysis/milan_week_power.csv.
Usage: python3 analysis/milan_week_reward.py   (from this run folder)"""
import csv, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
LABEL = {'fed-ddqn': 'DF-DRL-ASM (federated DDQN)', 'fed-ppo': 'Federated PPO', 'fed-qlearning': 'Federated Q-learning',
         'ind-ddqn': 'Independent DDQN', 'always-active': 'Always ACTIVE'}
COLOR = {'fed-ddqn': '#1f77b4', 'fed-ppo': '#2ca02c', 'fed-qlearning': '#9467bd', 'ind-ddqn': '#ff7f0e', 'always-active': '#555555'}

rows = list(csv.DictReader(open(os.path.join(ROOT, 'csv/milan_by_slot.csv'))))
clock = sorted({r['time'][11:16] for r in rows})
# per method: clock time -> day -> list of seed rewards
rew = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
load = defaultdict(list)
for r in rows:
    t = r['time'][11:16]
    rew[r['method']][t][r['day']].append(float(r['sbs_power_w']))
    if r['method'] == 'always-active':
        load[t].append(float(r['mean_load']))
hours = np.array([int(t[:2]) + int(t[3:]) / 60 for t in clock])
smooth = lambda y: np.convolve(np.pad(y, 3, mode='edge'), np.ones(6) / 6, mode='same')[3:-3]  # 1-hour moving average

fig, (ax, axl) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
out = []
for m in ['fed-ddqn', 'ind-ddqn', 'fed-ppo', 'fed-qlearning', 'always-active']:
    if m not in rew:
        continue
    daily = np.array([[np.mean(rew[m][t][d]) for t in clock] for d in sorted(rew[m][clock[0]])])  # days x slots (seed mean)
    mean = daily.mean(0)
    ax.plot(hours, smooth(mean), color=COLOR[m], lw=2.2 if m != 'always-active' else 2, ls='-' if m != 'always-active' else '--',
            label=f'{LABEL[m]} (week mean {mean.mean():.1f} W)')
    ax.fill_between(hours, smooth(daily.min(0)), smooth(daily.max(0)), color=COLOR[m], alpha=.12, lw=0)
    out += [dict(method=m, time=t, sbs_power_w_week_mean=round(v, 4)) for t, v in zip(clock, mean)]
ax.set_ylabel('Average power per SBS (W)'); ax.grid(alpha=.3)
ax.set_title('Real Milan traffic, 4-10 Nov 2013: SBS power over the day\n(mean of 7 days and 5 seeds, 1-hour moving average; band = range of the 7 daily means)',
             fontsize=11)
ax.set_ylim(0, 19.5)  # room above the curves for the legend
ax.legend(fontsize=8.5, loc='upper center', ncol=2, framealpha=.95)
axl.fill_between(hours, [np.mean(load[t]) for t in clock], step='mid', color='#9aa0a6', alpha=.6, lw=0)
axl.set_ylabel('Mean load'); axl.set_xlabel('Hour of day (Milan local time)'); axl.grid(alpha=.3)
axl.set_xlim(0, 24); axl.set_xticks(range(0, 25, 3))
fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'graphs/15e_milan_week_power.png'), dpi=150)
with open(os.path.join(ROOT, 'analysis/milan_week_power.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print('written graphs/15e_milan_week_power.png')

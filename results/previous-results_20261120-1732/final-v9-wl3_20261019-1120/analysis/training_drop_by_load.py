"""Training packet drop per episode, split by the episode's random load (load ~ U(0.3, 2.0) each episode).
Shows whether drop settles over training at normal loads (<= 1.0) and at overload (> 1.0).
Reads training/*/episodes.csv; writes analysis/training_drop_by_load.txt and graphs/18_training_drop_by_load.png."""
import csv, statistics as st
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
LABEL = {'fed-ddqn': 'DF-DRL-ASM (federated DDQN)', 'fed-ppo': 'Federated PPO', 'fed-qlearning': 'Federated Q-learning', 'ind-ddqn': 'Independent DDQN'}
COLOR = {'fed-ddqn': '#1f77b4', 'fed-ppo': '#2ca02c', 'fed-qlearning': '#9467bd', 'ind-ddqn': '#ff7f0e'}
BANDS = [('0.3-0.6', .3, .6), ('0.6-1.0', .6, 1.0), ('1.0-1.5', 1.0, 1.5), ('1.5-2.0', 1.5, 2.01)]
WINDOWS = [('episodes 20-119', 20, 120), ('episodes 200-399', 200, 400), ('episodes 500-599', 500, 600)]

rows = defaultdict(list)  # method -> (episode, load, drop) per seed-episode, network level (mean over the 7 agents)
for run in sorted(p for p in (ROOT / 'training').glob('*-seed*') if p.is_dir()):
    m = run.name.rsplit('-seed', 1)[0]
    ep = defaultdict(lambda: [0.0, 0, 0])  # episode -> [load, dropped, offered]
    for r in csv.DictReader(open(run / 'episodes.csv')):
        e = ep[int(r['episode'])]
        e[0] = float(r['load']); e[1] += int(float(r['dropped_packets'])); e[2] += int(float(r['dropped_packets'])) + int(float(r['delivered_packets']))
    for k, (load, d, n) in ep.items():
        rows[m].append((k, load, d / n if n else 0.0))

out = ['Training packet drop (%) by load band and training stage; network level, all 5 seeds pooled (n = episodes)', '']
for m in LABEL:
    out.append(f'== {m}')
    out.append(f"{'':18s}" + ''.join(f'{b:>16s}' for b, _, _ in BANDS))
    for wn, a, b in WINDOWS:
        cells = []
        for bn, lo, hi in BANDS:
            v = [100 * d for k, l, d in rows[m] if a <= k < b and lo <= l < hi]
            cells.append(f'{st.mean(v):6.1f} (n={len(v):3d})' if v else '-')
        out.append(f'{wn:18s}' + ''.join(f'{c:>16s}' for c in cells))
    out.append('')
(ROOT / 'analysis' / 'training_drop_by_load.txt').write_text('\n'.join(out) + '\n')
print('\n'.join(out))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=False)
for ax, (title, lo, hi) in zip(axes, [('Episodes with normal load (0.3-1.0)', .3, 1.0), ('Episodes with overload (1.0-2.0)', 1.0, 2.01)]):
    for m in LABEL:
        per = defaultdict(list)
        for k, l, d in rows[m]:
            if lo <= l < hi:
                per[k // 25].append(100 * d)
        xs = sorted(per)
        ax.plot([25 * x + 12.5 for x in xs], [st.mean(per[x]) for x in xs], color=COLOR[m], lw=2, marker='o', ms=3, label=LABEL[m])
    ax.axvspan(0, 20, color='#bbbbbb', alpha=.35, lw=0)
    if hi <= 1.0:
        ax.axhline(5, color='red', ls='--', lw=1, label='CP2 QoS limit 5%')
    ax.set_title(title); ax.set_xlabel('Training episode (25-episode bins, 5 seeds pooled)'); ax.set_ylabel('Packet drop (%)'); ax.grid(alpha=.3)
axes[0].legend(fontsize=8)
fig.suptitle('Training packet drop by load (grey = Active warm-up)', fontsize=11)
fig.tight_layout(); fig.savefig(ROOT / 'graphs' / '18_training_drop_by_load.png', dpi=150)
print('written graphs/18_training_drop_by_load.png')

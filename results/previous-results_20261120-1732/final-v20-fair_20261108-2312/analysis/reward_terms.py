"""v20 reward split (copy of final-v19-fixed42_20261104-1215/analysis/reward_terms.py; adds PPO sampled = main PPO result).

Splits the test reward into its five terms: r = w_E*E + w_R*R - w_L*L - w_D*D - w_C*C, with the run's own weights
(v19: E 1, R 2, L 3, D 2, C 0.2, read from config.json). Reads evaluation/<run>/steps.csv for the fixed loads
0.1-1.0 and the Milan week. Writes csv/reward_terms_by_seed.csv, analysis/reward_terms.txt and
graphs/4-reward-split/19_reward_terms.png.   Usage: python3 analysis/reward_terms.py  (from the run folder)"""
import csv, json, re, statistics as st
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ---- names and settings ----
# Short legend names (user graph rule). SIGN: gains (+) are E and R, penalties (-) are L, D and C.
# Fixed loads 0.1-1.0 = the CP2 test range (1.5 and 2.0 are overload, even Always ACTIVE drops > 5% at 2.0).
ROOT = Path(__file__).resolve().parent.parent
COL = {'E': 'energy', 'R': 'throughput', 'L': 'loss_component', 'D': 'delay', 'C': 'switching'}
SIGN = {'E': 1, 'R': 1, 'L': -1, 'D': -1, 'C': -1}
NAME = {'E': 'Energy (E)', 'R': 'Throughput (R)', 'L': 'Packet loss (L)', 'D': 'Delay (D)', 'C': 'Switching (C)'}
LABEL = {'fed-ddqn': 'Federated DDQN', 'fed-ppo-sampled': 'Federated PPO (sampled)', 'fed-ppo': 'Federated PPO (greedy)',
         'fed-qlearning': 'Federated Q-learning',
         'ind-ddqn': 'Independent DDQN', 'always-active': 'Always ACTIVE'}
METHODS = list(LABEL)
SYN = ['0.1', '0.3', '0.5', '1']


# ---- one test folder -> mean of each raw term ----
# Mean over every SBS-step of the folder, plus the logged reward (used to check the split adds up).
# The weights come from that folder's config.json, so the split always matches what the agent was scored with.
def one(d):
    w = json.loads((d / 'config.json').read_text())['weights']
    s = {k: 0.0 for k in 'ERLDC'}
    rew, n = 0.0, 0
    with open(d / 'steps.csv') as f:
        for r in csv.DictReader(f):
            for k, c in COL.items():
                s[k] += float(r[c])
            rew += float(r['reward'])
            n += 1
    m = re.match(r'(.+?)(?:-seed(\d+))?-l(milan-)?(.+)$', d.name)
    return dict(method=m.group(1), seed=m.group(2) or '-', test='milan' if m.group(3) else 'synthetic',
                load_or_day=m.group(4), steps=n, **{f'w_{k}': w[i] for i, k in enumerate('ERLDC')},
                **{k: s[k] / n for k in 'ERLDC'}, reward=rew / n)


# ---- weighted contribution of each term ----
# method -> term -> weighted contribution, mean over seeds of the mean over the chosen loads/days.
# Always ACTIVE has one run per load/day (seed '-'), so its "mean over seeds" is that single run.
def agg(rows, test, sel):
    out = {}
    for m in METHODS:
        rs = [r for r in rows if r['method'] == m and r['test'] == test and sel(r['load_or_day'])]
        if not rs:
            continue
        seeds = sorted({r['seed'] for r in rs})
        per_seed = {k: [st.mean(SIGN[k] * r[f'w_{k}'] * r[k] for r in rs if r['seed'] == s) for s in seeds] for k in 'ERLDC'}
        per_seed['reward'] = [st.mean(r['reward'] for r in rs if r['seed'] == s) for s in seeds]
        out[m] = {k: st.mean(v) for k, v in per_seed.items()}
    return out


if __name__ == '__main__':
    # ---- read every finished test folder ----
    # Saved to csv/reward_terms_by_seed.csv as evidence; the check line shows weighted terms = logged reward.
    # Training folders are not used here, only the tested (chosen) checkpoints.
    dirs = [d for d in sorted((ROOT / 'evaluation').iterdir())
            if d.is_dir() and (d / 'summary.json').exists() and (d / 'steps.csv').exists()]
    with ProcessPoolExecutor(16) as ex:
        rows = list(ex.map(one, dirs))
    with open(ROOT / 'csv' / 'reward_terms_by_seed.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    worst = max(abs(sum(SIGN[k] * r[f'w_{k}'] * r[k] for k in 'ERLDC') - r['reward']) for r in rows)

    syn = agg(rows, 'synthetic', lambda x: x in SYN)
    mil = agg(rows, 'milan', lambda x: True)
    byload = {l: agg(rows, 'synthetic', lambda x, l=l: x == l) for l in SYN}

    # ---- text table (analysis/reward_terms.txt) ----
    # Each column = weighted contribution; the last column = the logged reward per SBS per step.
    # Also the difference to Federated DDQN and the spread over the 5 seeds.
    wt = {k: rows[0][f'w_{k}'] for k in 'ERLDC'}
    txt = [f'Reward split into weighted terms (weights E {wt["E"]:g}, R {wt["R"]:g}, L {wt["L"]:g}, D {wt["D"]:g}, C {wt["C"]:g}); '
           f'per SBS per step, mean over 5 training seeds.',
           f'Check: weighted terms minus logged reward, largest gap over {len(rows)} test folders = {worst:.1e}', '']
    for title, A in [('FIXED LOADS 0.1-1.0', syn), ('MILAN WEEK 4-10 Nov 2013', mil)]:
        txt.append(f'== {title}')
        txt.append(f"{'method':16s}" + ''.join(f'{("+" if SIGN[k] > 0 else "-") + f"{wt[k]:g}" + k:>9s}' for k in 'ERLDC') + f"{'reward':>9s}")
        for m, v in A.items():
            txt.append(f'{m:16s}' + ''.join(f'{v[k]:9.3f}' for k in 'ERLDC') + f"{v['reward']:9.3f}")
        ref = A['fed-ddqn']
        txt.append('difference to federated DDQN (positive = this method gets more reward from the term):')
        for m, v in A.items():
            if m != 'fed-ddqn':
                txt.append(f'{m:16s}' + ''.join(f'{v[k] - ref[k]:+9.3f}' for k in 'ERLDC') + f"{v['reward'] - ref['reward']:+9.3f}")
        txt.append('')
    txt.append('== Spread of the total reward across the 5 training seeds')
    for test, sel in [('synthetic', lambda x: x in SYN), ('milan', lambda x: True)]:
        for m in METHODS:
            seeds = sorted({r['seed'] for r in rows if r['method'] == m})
            per = [st.mean(r['reward'] for r in rows if r['method'] == m and r['seed'] == s and r['test'] == test and sel(r['load_or_day']))
                   for s in seeds]
            if len(per) > 1:
                txt.append(f'{test:10s} {m:14s} per seed {[round(x, 3) for x in per]}  mean {st.mean(per):.3f}  sd {st.stdev(per):.3f}')
    txt.append('')
    txt.append('== FIXED LOADS by load: weighted terms per method')
    for l in SYN:
        txt.append(f'-- load {l}')
        for m, v in byload[l].items():
            txt.append(f'{m:16s}' + ''.join(f'{v[k]:9.3f}' for k in 'ERLDC') + f"{v['reward']:9.3f}")
    (ROOT / 'analysis' / 'reward_terms.txt').write_text('\n'.join(txt) + '\n')
    print('\n'.join(txt))

    # ---- graph: one bar per method ----
    # Gains stack to the right of 0, penalties to the left; the black diamond = net reward.
    # Short titles (user rule); same x-scale on both panels so they can be compared.
    TC = {'E': '#2a9d8f', 'R': '#8ab17d', 'L': '#e76f51', 'D': '#f4a261', 'C': '#9c89b8'}
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharex=True)
    for ax, (title, A) in zip(axes, [('Fixed loads 0.1-1.0', syn), ('Milan week', mil)]):
        ms = [m for m in METHODS if m in A][::-1]
        y = np.arange(len(ms))
        pos, neg = np.zeros(len(ms)), np.zeros(len(ms))
        for k in 'ERLDC':
            v = np.array([A[m][k] for m in ms])
            left = pos if SIGN[k] > 0 else neg
            ax.barh(y, v, left=left.copy(), color=TC[k], edgecolor='white', height=.62, label=NAME[k])
            left += v
        ax.scatter([A[m]['reward'] for m in ms], y, marker='D', s=46, color='black', zorder=3, label='Net reward')
        for yi, m in zip(y, ms):
            ax.text(pos[yi] + .02, yi, f"net {A[m]['reward']:.2f}", va='center', fontsize=8.5)
        ax.axvline(0, color='#333', lw=.8)
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[m] for m in ms], fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.grid(axis='x', alpha=.3)
        ax.set_xlabel('Reward per SBS per step')
    lo = min(min(sum(A[m][k] for k in 'LDC') for m in A) for A in (syn, mil))  # largest total penalty
    hi = max(max(A[m]['E'] + A[m]['R'] for m in A) for A in (syn, mil))
    axes[0].set_xlim(min(-.1, lo * 1.15), hi * 1.18)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, fontsize=8.5, frameon=False)
    fig.suptitle('Reward split (mean of 5 seeds)', fontsize=12)
    fig.tight_layout(rect=(0, .08, 1, 1))
    out = ROOT / 'graphs' / '4-reward-split'
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / '19_reward_terms.png', dpi=150)
    print('written graphs/4-reward-split/19_reward_terms.png and csv/reward_terms_by_seed.csv')

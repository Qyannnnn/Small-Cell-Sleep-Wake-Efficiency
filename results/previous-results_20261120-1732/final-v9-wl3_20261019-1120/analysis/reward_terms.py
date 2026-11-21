"""Split the test reward into its five CP2 terms: r = w_E*E + w_R*R - w_L*L - w_D*D - w_C*C (weights 1, 1, 3, 1, 0.2).
Reads evaluation/<run>/raw-logs.tar.xz (steps.csv: energy, throughput, loss_component, delay, switching, reward per
SBS per step) for the synthetic loads and the Milan week. Writes csv/reward_terms_by_seed.csv,
analysis/reward_terms.txt and graphs/19_reward_terms.png.  Usage: python3 analysis/reward_terms.py  (from the run folder)"""
import csv, io, json, re, statistics as st, subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
W = dict(zip('ERLDC', [1.0, 1.0, 3.0, 1.0, 0.2]))  # tests are always scored with the CP2 weights (checked below against the logged reward)
COL = {'E': 'energy', 'R': 'throughput', 'L': 'loss_component', 'D': 'delay', 'C': 'switching'}
SIGN = {'E': 1, 'R': 1, 'L': -1, 'D': -1, 'C': -1}
NAME = {'E': 'Energy (E)', 'R': 'Throughput (R)', 'L': 'Packet loss (L)', 'D': 'Delay (D)', 'C': 'Switching (C)'}
LABEL = {'fed-ddqn': 'DF-DRL-ASM (federated DDQN)', 'fed-ppo': 'Federated PPO', 'fed-qlearning': 'Federated Q-learning',
         'ind-ddqn': 'Independent DDQN', 'always-active': 'Always ACTIVE'}
METHODS = list(LABEL)
SYN = ['0.1', '0.3', '0.5', '1']


def one(d):
    """Mean of each raw term and of the logged reward over every SBS-step of one evaluation folder."""
    raw = subprocess.run(['tar', '-xJOf', str(d / 'raw-logs.tar.xz'), 'steps.csv'], capture_output=True, check=True).stdout
    s = {k: 0.0 for k in 'ERLDC'}; rew = 0.0; n = 0
    for r in csv.DictReader(io.StringIO(raw.decode())):
        for k, c in COL.items():
            s[k] += float(r[c])
        rew += float(r['reward']); n += 1
    m = re.match(r'(.+?)(?:-seed(\d+))?-l(milan-)?(.+)$', d.name)
    return dict(method=m.group(1), seed=m.group(2) or '-', test='milan' if m.group(3) else 'synthetic', load_or_day=m.group(4),
                steps=n, **{k: s[k] / n for k in 'ERLDC'}, reward=rew / n)


if __name__ == '__main__':
    dirs = [d for d in sorted((ROOT / 'evaluation').iterdir()) if d.is_dir() and (d / 'raw-logs.tar.xz').exists()]
    with ProcessPoolExecutor(20) as ex:
        rows = list(ex.map(one, dirs))
    with open(ROOT / 'csv' / 'reward_terms_by_seed.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # check: weighted terms add up to the logged reward
    worst = max(abs(sum(SIGN[k] * W[k] * r[k] for k in 'ERLDC') - r['reward']) for r in rows)

    def agg(test, sel):
        """method -> term -> weighted contribution, mean over seeds of the mean over the selected loads/days."""
        out = {}
        for m in METHODS:
            rs = [r for r in rows if r['method'] == m and r['test'] == test and sel(r['load_or_day'])]
            if not rs:
                continue
            seeds = sorted({r['seed'] for r in rs})
            per_seed = {k: [st.mean(SIGN[k] * W[k] * r[k] for r in rs if r['seed'] == s) for s in seeds] for k in 'ERLDC'}
            per_seed['reward'] = [st.mean(r['reward'] for r in rs if r['seed'] == s) for s in seeds]
            out[m] = {k: st.mean(v) for k, v in per_seed.items()}
        return out

    syn = agg('synthetic', lambda x: x in SYN)
    mil = agg('milan', lambda x: True)
    byload = {l: agg('synthetic', lambda x, l=l: x == l) for l in SYN}

    txt = [f'Reward split into weighted terms (weights E {W["E"]:g}, R {W["R"]:g}, L {W["L"]:g}, D {W["D"]:g}, C {W["C"]:g}); '
           f'per SBS per step, mean over 5 training seeds.',
           f'Check: weighted terms minus logged reward, largest gap over {len(rows)} test folders = {worst:.1e}', '']
    for title, A in [('SYNTHETIC TEST, loads 0.1-1.0', syn), ('MILAN WEEK 4-10 Nov 2013', mil)]:
        txt.append(f'== {title}')
        txt.append(f"{'method':16s}" + ''.join(f'{("+" if SIGN[k] > 0 else "-") + str(W[k]).rstrip("0").rstrip(".") + k:>9s}' for k in 'ERLDC') + f"{'reward':>9s}")
        for m, v in A.items():
            txt.append(f'{m:16s}' + ''.join(f'{v[k]:9.3f}' for k in 'ERLDC') + f"{v['reward']:9.3f}")
        ref = A['fed-ddqn']
        txt.append('difference to federated DDQN (positive = this method gets more reward from the term):')
        for m, v in A.items():
            if m != 'fed-ddqn':
                txt.append(f'{m:16s}' + ''.join(f'{v[k] - ref[k]:+9.3f}' for k in 'ERLDC') + f"{v['reward'] - ref['reward']:+9.3f}")
        txt.append('')
    txt.append('== Spread of the total reward across the 5 training seeds (is a gap between methods larger than this?)')
    for test, sel in [('synthetic', lambda x: x in SYN), ('milan', lambda x: True)]:
        for m in METHODS:
            seeds = sorted({r['seed'] for r in rows if r['method'] == m})
            per = [st.mean(r['reward'] for r in rows if r['method'] == m and r['seed'] == s and r['test'] == test and sel(r['load_or_day']))
                   for s in seeds]
            if len(per) > 1:
                txt.append(f'{test:10s} {m:14s} per seed {[round(x, 3) for x in per]}  mean {st.mean(per):.3f}  sd {st.stdev(per):.3f}')
    txt.append('')
    txt.append('== SYNTHETIC TEST by load: weighted terms per method')
    for l in SYN:
        txt.append(f'-- load {l}')
        for m, v in byload[l].items():
            txt.append(f'{m:16s}' + ''.join(f'{v[k]:9.3f}' for k in 'ERLDC') + f"{v['reward']:9.3f}")
    (ROOT / 'analysis' / 'reward_terms.txt').write_text('\n'.join(txt) + '\n')
    print('\n'.join(txt))

    # figure: one horizontal bar per method; gains to the right, penalties to the left, net reward as a diamond
    TC = {'E': '#2a9d8f', 'R': '#8ab17d', 'L': '#e76f51', 'D': '#f4a261', 'C': '#9c89b8'}
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharex=True)
    for ax, (title, A) in zip(axes, [('Synthetic test, loads 0.1-1.0', syn), ('Real Milan traffic, 4-10 Nov 2013', mil)]):
        ms = [m for m in METHODS if m in A][::-1]
        y = np.arange(len(ms))
        pos = np.zeros(len(ms)); neg = np.zeros(len(ms))
        for k in 'ERLDC':
            v = np.array([A[m][k] for m in ms])
            if SIGN[k] > 0:
                ax.barh(y, v, left=pos, color=TC[k], edgecolor='white', height=.62, label=NAME[k]); pos += v
            else:
                ax.barh(y, v, left=neg, color=TC[k], edgecolor='white', height=.62, label=NAME[k]); neg += v
        ax.scatter([A[m]['reward'] for m in ms], y, marker='D', s=46, color='black', zorder=3, label='Net reward')
        for yi, m in zip(y, ms):
            ax.text(pos[yi] + .01, yi, f"net {A[m]['reward']:.2f}", va='center', fontsize=8.5)
        ax.axvline(0, color='#333', lw=.8)
        ax.set_yticks(y); ax.set_yticklabels([LABEL[m] for m in ms], fontsize=9)
        ax.set_title(title, fontsize=11); ax.grid(axis='x', alpha=.3)
        ax.set_xlabel('Weighted contribution to the reward per SBS per step')
    axes[0].set_xlim(-0.45, 1.25)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, fontsize=8.5, frameon=False)
    fig.suptitle('What the reward is made of: gains (right of 0) minus penalties (left of 0); mean of 5 seeds', fontsize=11)
    fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(ROOT / 'graphs' / '19_reward_terms.png', dpi=150)
    print('written graphs/19_reward_terms.png and csv/reward_terms_by_seed.csv')

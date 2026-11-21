"""v19: why PPO is called unreliable - every PPO training seed shown on its own, next to Federated DDQN.

Reads the saved v19 results only (no simulation):
  csv/checkpoint_validation.csv   validation drop of every checkpoint (every 50 episodes, validation seed 90000)
  test-seeds-v19*/csv/test_seed_metrics.csv   150 test seeds (random load, and fixed loads 0.3 / 0.5 / 1.0)
  csv/milan_by_seed.csv           Milan week per training seed and day
Writes analysis/ppo_per_seed.txt and graphs/5-ppo/ppo_checkpoints.png, graphs/5-ppo/ppo_per_seed.png.
Usage: python3 analysis/ppo_per_seed.py  (from the run folder)"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT.parent
TESTS = {'random 0.1-1': 'test-seeds-v19_20261104-1215', 'load 0.3': 'test-seeds-v19-load0.3_20261104-1215',
         'load 0.5': 'test-seeds-v19-load0.5_20261104-1215', 'load 1.0': 'test-seeds-v19-load1.0_20261104-1215'}
METHODS = {'fed-ppo': ('Federated PPO', '#2ca02c'), 'fed-ddqn': ('Federated DDQN', '#1f77b4')}
SEEDS = ['13', '10013', '20013', '30013', '40013']


# ---- checkpoints: validation drop per saved episode ----
# One row per run and checkpoint; "worst" = the highest drop over validation loads 0.3 / 0.7 / 1.0.
# The chosen checkpoint is read from checkpoint_selection.txt ("<- chosen").
val = defaultdict(list)
for r in csv.DictReader(open(ROOT / 'csv' / 'checkpoint_validation.csv')):
    val[r['run']].append((int(r['episode']), float(r['worst_drop_pct']), float(r['drop_pct_l0.7']), float(r['drop_pct_l1.0'])))
chosen, run = {}, None
for line in open(ROOT / 'checkpoint_selection.txt'):
    if line.startswith('== '):
        run = line[3:].strip()
    elif '<- chosen' in line and run:
        chosen[run] = int(line.split()[0])


# ---- tests: per training seed, saving and drop over the 150 test seeds ----
# Saving per test seed = 1 - SBS power / Always ACTIVE SBS power on the same test seed.
# "over 5%" = number of the 150 test seeds where this one model dropped more than 5%.
def test_stats(folder):
    rows = list(csv.DictReader(open(RES / folder / 'csv' / 'test_seed_metrics.csv')))
    base = {r['test_seed']: float(r['sbs_power_w']) for r in rows if r['method'] == 'always-active'}
    out = {}
    for m in METHODS:
        for s in SEEDS:
            rs = [r for r in rows if r['method'] == m and r['seed'] == s]
            drop = [float(r['drop_pct']) for r in rs]
            sav = [100 * (1 - float(r['sbs_power_w']) / base[r['test_seed']]) for r in rs]
            out[(m, s)] = dict(saving=np.mean(sav), drop=np.mean(drop), over5=sum(d > 5 for d in drop), worst=max(drop))
    return out


tests = {name: test_stats(f) for name, f in TESTS.items()}


# ---- Milan: per training seed, mean over the 7 days ----
mil = defaultdict(list)
for r in csv.DictReader(open(ROOT / 'csv' / 'milan_by_seed.csv')):
    mil[(r['method'], r['seed'])].append((float(r['sbs_energy_saving_pct']), 100 * float(r['drop_rate'])))


# ---- text table ----
# One line per training seed: chosen checkpoint, then saving / drop / seeds over 5% for each test.
txt = ['v19 per training seed (each line = one trained model). saving % / drop % / test seeds (of 150) with drop > 5%',
       'chosen = checkpoint episode used for testing (validation seed 90000; ok = drop <= 5% at loads 0.3/0.7/1.0)', '']
for m, (label, _) in METHODS.items():
    txt.append(f'== {label}')
    txt.append(f"{'seed':>6} {'chosen':>7} {'val ok':>6}  " + '  '.join(f'{n:>22}' for n in TESTS) + f"  {'Milan week':>16}")
    for s in SEEDS:
        run = f'{m}-seed{s}'
        ok = [w for e, w, _, _ in val[run] if e == chosen[run]][0] <= 5
        cells = '  '.join(f"{t[(m, s)]['saving']:6.1f} / {t[(m, s)]['drop']:5.2f} / {t[(m, s)]['over5']:3d}" for t in tests.values())
        ms = mil[(m, s)]
        txt.append(f"{s:>6} {chosen[run]:>7} {'yes' if ok else 'NO':>6}  {cells}  {np.mean([x[0] for x in ms]):6.1f} / {np.mean([x[1] for x in ms]):5.2f}")
    txt.append('')
txt.append('Validation drop at load 1.0 for every PPO checkpoint (episode: drop %):')
for s in SEEDS:
    run = f'fed-ppo-seed{s}'
    txt.append(f'  seed {s:>5}: ' + ', '.join(f'{e}: {d10:.1f}' for e, _, _, d10 in sorted(val[run])))
(ROOT / 'analysis' / 'ppo_per_seed.txt').write_text('\n'.join(txt) + '\n')
print('\n'.join(txt))

OUT = ROOT / 'graphs' / '5-ppo'
OUT.mkdir(parents=True, exist_ok=True)


# ---- graph 1: validation drop of every checkpoint, one line per training seed ----
# Left PPO, right Federated DDQN, same y-axis. Star = the checkpoint that was tested.
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
shades = ['#08306b', '#2171b5', '#6baed6', '#41ab5d', '#a1d99b']
for ax, (m, (label, _)) in zip(axes, METHODS.items()):
    for s, c in zip(SEEDS, shades):
        run = f'{m}-seed{s}'
        e, w = zip(*[(e, w) for e, w, _, _ in sorted(val[run])])
        ax.plot(e, w, marker='o', ms=4, lw=1.4, color=c, label=f'Seed {s}')
        ce = chosen[run]
        ax.plot(ce, dict(zip(e, w))[ce], marker='*', ms=15, color=c, mec='black', zorder=5)
    ax.axhline(5, color='red', ls=':', lw=1.2, label='QoS limit 5%')
    ax.set_title(label)
    ax.set_xlabel('Checkpoint (training episode)')
    ax.grid(alpha=.3)
axes[0].set_ylabel('Worst validation drop (%)')
axes[1].legend(fontsize=8, loc='upper right')
fig.suptitle('Validation drop of every checkpoint (star = tested)', fontsize=12)
fig.tight_layout()
fig.savefig(OUT / 'ppo_checkpoints.png', dpi=150)
plt.close(fig)


# ---- graph 2: each trained model on the 150 random-load test seeds ----
# Bars per training seed: energy saving (left) and packet drop (right), PPO next to Federated DDQN.
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
x = np.arange(len(SEEDS))
t = tests['random 0.1-1']
for i, (m, (label, col)) in enumerate(METHODS.items()):
    axes[0].bar(x + (i - .5) * .38, [t[(m, s)]['saving'] for s in SEEDS], .36, color=col, label=label)
    axes[1].bar(x + (i - .5) * .38, [t[(m, s)]['drop'] for s in SEEDS], .36, color=col, label=label)
axes[1].axhline(5, color='red', ls=':', lw=1.2, label='QoS limit 5%')
for ax, yl, title in [(axes[0], 'Energy saving (%)', 'Energy saving'), (axes[1], 'Packet drop (%)', 'Packet drop')]:
    ax.set_xticks(x)
    ax.set_xticklabels([f'Seed {s}' for s in SEEDS])
    ax.set_ylabel(yl)
    ax.set_title(title)
    ax.grid(axis='y', alpha=.3)
axes[1].legend(fontsize=8)
fig.suptitle('Each trained model on 150 test seeds (load U(0.1, 1))', fontsize=12)
fig.tight_layout()
fig.savefig(OUT / 'ppo_per_seed.png', dpi=150)
plt.close(fig)
print('written analysis/ppo_per_seed.txt, graphs/5-ppo/ppo_checkpoints.png, graphs/5-ppo/ppo_per_seed.png')

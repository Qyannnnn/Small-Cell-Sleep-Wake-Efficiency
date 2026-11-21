"""PPO greedy vs PPO sampled vs Federated DDQN (v19), side by side.

Greedy = PPO picks its most likely action at test time (the original v19 results).
Sampled = PPO picks its action by chance from its policy, the same way it acted in training (run-ppo-sampled.py).
DDQN and Always ACTIVE are the original v19 runs (not rerun).

Sources (all already saved; this script only reads them):
  test sets : results/test-seeds-v19*_20261104-1215/csv/  (greedy, DDQN, AA)  and  test-seeds-*/csv/ here (sampled)
  Milan     : combined-view/csv/milan_by_seed.csv   (plot-results.py on links to every v19 run + the sampled runs)
  fixed load: combined-view/csv/evaluation_summary.csv
Writes ppo_greedy_vs_sampled.txt, csv/ppo_greedy_vs_sampled.csv, graphs/ppo_greedy_vs_sampled_*.png here."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
R = HERE.parent
GREEDY = {'Random load': 'test-seeds-v19_20261104-1215', 'Load 0.3': 'test-seeds-v19-load0.3_20261104-1215',
          'Load 0.5': 'test-seeds-v19-load0.5_20261104-1215', 'Load 1.0': 'test-seeds-v19-load1.0_20261104-1215'}
SAMPLED = {'Random load': 'test-seeds-random', 'Load 0.3': 'test-seeds-load0.3', 'Load 0.5': 'test-seeds-load0.5',
           'Load 1.0': 'test-seeds-load1.0'}
AGENTS = [('fed-ppo', 'PPO greedy', '#2ca02c'), ('fed-ppo-sampled', 'PPO sampled', '#17becf'),
          ('fed-ddqn', 'Federated DDQN', '#1f77b4')]
(HERE / 'csv').mkdir(exist_ok=True)
(HERE / 'graphs').mkdir(exist_ok=True)


# ---- the 4 test sets (150 test seeds each) ----
# Mean over test seeds of the mean over the 5 models; "seeds > 5%" = test seeds whose mean drop is above 5%.
def test_summary(folder, method):
    for r in csv.DictReader(open(R / folder / 'csv' / 'test_seed_summary.csv')):
        if r['method'] == method:
            return dict(saving=float(r['energy_saving_pct']), drop=float(r['drop_pct']), ee=float(r['ee_mbit_per_j']),
                        over5=int(r['test_seeds_mean_drop_over_5pct']))


rows = []
for name in GREEDY:
    rows.append(dict(test=name, agent='fed-ppo', **test_summary(GREEDY[name], 'fed-ppo')))
    rows.append(dict(test=name, agent='fed-ppo-sampled', **test_summary(f'{HERE.name}/{SAMPLED[name]}', 'fed-ppo')))
    rows.append(dict(test=name, agent='fed-ddqn', **test_summary(GREEDY[name], 'fed-ddqn')))
    rows.append(dict(test=name, agent='always-active', **test_summary(GREEDY[name], 'always-active')))


# ---- Milan week (7 days x 144 ten-minute slots) ----
# Mean over the 5 models and 7 days; "slots > 5%" = share of 10-min slots with drop above 5%.
milan = defaultdict(list)
for r in csv.DictReader(open(HERE / 'combined-view' / 'csv' / 'milan_by_seed.csv')):
    milan[r['method']].append(r)
for m in ['fed-ppo', 'fed-ppo-sampled', 'fed-ddqn', 'always-active']:
    rs = milan[m]
    rows.append(dict(test='Milan week', agent=m, saving=np.mean([float(r['sbs_energy_saving_pct']) for r in rs]),
                     drop=100 * np.mean([float(r['drop_rate']) for r in rs]),
                     ee=np.mean([float(r['ee_sbs_bit_per_j']) for r in rs]) / 1e6,
                     over5=100 * np.mean([float(r['slots_over_5pct_drop']) for r in rs])))

# Milan per model (seed): which PPO models work
milan_seed = defaultdict(lambda: defaultdict(list))
for m in ['fed-ppo', 'fed-ppo-sampled', 'fed-ddqn']:
    for r in milan[m]:
        milan_seed[m][r['seed']].append(r)

# ---- fixed loads 0.1-2.0 (3 episodes each, sim seed 90000 = also the checkpoint-check seed) ----
fixed = {}
for r in csv.DictReader(open(HERE / 'combined-view' / 'csv' / 'evaluation_summary.csv')):
    fixed[(r['method'], r['load'])] = (float(r['sbs_energy_saving_pct_mean']), 100 * float(r['drop_rate_mean']))
loads = sorted({l for _, l in fixed}, key=float)

# ---- write the evidence ----
with open(HERE / 'csv' / 'ppo_greedy_vs_sampled.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['test', 'agent', 'saving', 'drop', 'ee', 'over5'])
    w.writeheader()
    w.writerows(rows)

NAME = {'fed-ppo': 'PPO greedy', 'fed-ppo-sampled': 'PPO sampled', 'fed-ddqn': 'Federated DDQN', 'always-active': 'Always ACTIVE'}
txt = ['PPO greedy vs PPO sampled vs Federated DDQN (v19). Saving = SBS energy saved vs Always ACTIVE.',
       'Test sets: 150 test seeds, mean of 5 models; last column = test seeds with mean drop > 5%.',
       'Milan: whole week, mean of 5 models; last column = % of 10-min slots with drop > 5%.', '',
       f'{"Test":12s} {"Agent":15s} {"Saving %":>9s} {"Drop %":>7s} {"SBS EE":>7s} {">5%":>6s}']
for r in rows:
    txt.append(f'{r["test"]:12s} {NAME[r["agent"]]:15s} {r["saving"]:9.1f} {r["drop"]:7.2f} {r["ee"]:7.2f} {r["over5"]:6.1f}')
txt += ['', 'Milan week per model (saving %, drop %):']
for m in ['fed-ppo', 'fed-ppo-sampled', 'fed-ddqn']:
    parts = []
    for s in sorted(milan_seed[m], key=int):
        rs = milan_seed[m][s]
        parts.append(f'seed {s}: {np.mean([float(r["sbs_energy_saving_pct"]) for r in rs]):4.1f} / '
                     f'{100 * np.mean([float(r["drop_rate"]) for r in rs]):4.2f}')
    txt.append(f'  {NAME[m]:15s} ' + ' | '.join(parts))
txt += ['', 'Fixed loads (3 episodes, sim seed 90000 = also the checkpoint-check seed, so not fully independent):',
        f'  {"Agent":15s} ' + ' '.join(f'{"load " + l:>14s}' for l in loads)]
for m in ['fed-ppo', 'fed-ppo-sampled', 'fed-ddqn']:
    txt.append(f'  {NAME[m]:15s} ' + ' '.join(f'{fixed[(m, l)][0]:5.1f}% /{fixed[(m, l)][1]:5.2f}%' for l in loads))
txt += ['  (each cell = saving / drop)']
(HERE / 'ppo_greedy_vs_sampled.txt').write_text('\n'.join(txt) + '\n')
print('\n'.join(txt))

# ---- bar charts: one per metric, groups = test sets, bars = agents ----
tests = list(GREEDY) + ['Milan week']
for key, ylabel, title, fname, qos in [
        ('saving', 'Energy saving (%)', 'Energy saving', 'saving', None),
        ('drop', 'Packet drop (%)', 'Packet drop', 'drop', 5),
        ('ee', 'SBS EE (Mbit/J)', 'SBS energy efficiency', 'sbs_ee', None)]:
    fig, ax = plt.subplots(figsize=(10, 4.6))
    wbar = .26
    for i, (m, lab, col) in enumerate(AGENTS):
        vals = [next(r[key] for r in rows if r['test'] == t and r['agent'] == m) for t in tests]
        xs = np.arange(len(tests)) + (i - 1) * wbar
        ax.bar(xs, vals, wbar * .92, color=col, label=lab)
        for x, v in zip(xs, vals):
            ax.text(x, v, f'{v:.1f}' if key != 'ee' else f'{v:.2f}', ha='center', va='bottom', fontsize=7)
    if qos:
        ax.axhline(qos, color='red', ls=':', lw=1.2, label='QoS limit 5%')
    ax.set_xticks(np.arange(len(tests)))
    ax.set_xticklabels(tests)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(axis='y', alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / 'graphs' / f'ppo_greedy_vs_sampled_{fname}.png', dpi=150)
    plt.close(fig)

#!/usr/bin/env python3
"""Validation graphs for v19: how the tested checkpoint of every training run was chosen.

One figure per agent. Top panel = validation reward of every saved copy (episode 200 ... 600), bottom panel = its
worst packet drop over the 3 validation loads (0.3 / 0.7 / 1.0, seed 90000, 2 episodes each), with the 5% limit.
One line per training seed. Star = the chosen copy, cross = copy that failed the 5% rule.

Data (no new simulation): csv/checkpoint_validation.csv of final-v19 (greedy) and of ppo-sampled-v19 (PPO sampled).
Usage: .venv/bin/python results/final-v19-fixed42_20261104-1215/analysis/plot_validation.py
Output: results/final-v19-fixed42_20261104-1215/graphs/6-validation/
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ---- 1. Where the data is ----
# Greedy agents come from the main v19 folder, PPO sampled from its own re-selection folder.
FINAL = Path(__file__).resolve().parents[1]
SAMPLED = FINAL.parent / 'ppo-sampled-v19_20261108-1307'
OUT = FINAL / 'graphs' / '6-validation'
OUT.mkdir(parents=True, exist_ok=True)

AGENTS = [  # (file name, title, folder, run prefix)
    ('fed-ddqn', 'Federated DDQN', FINAL, 'fed-ddqn-seed'),
    ('ind-ddqn', 'Independent DDQN', FINAL, 'ind-ddqn-seed'),
    ('fed-ppo-sampled', 'Federated PPO (sampled)', SAMPLED, 'fed-ppo-seed'),
    ('fed-ppo-greedy', 'Federated PPO (greedy)', FINAL, 'fed-ppo-seed'),
    ('fed-qlearning', 'Federated Q-learning', FINAL, 'fed-qlearning-seed'),
]
SEEDS = ['13', '10013', '20013', '30013', '40013']
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
DROP_LIMIT = 5.0


# ---- 2. Read the validation table and the chosen copy of every run ----
# The chosen episode is read from selected/<run>/summary.json, so the star is exactly what testing used.
def load(folder, prefix):
    rows = list(csv.DictReader(open(folder / 'csv' / 'checkpoint_validation.csv')))
    runs = {}
    for seed in SEEDS:
        run = prefix + seed
        pts = sorted((int(r['episode']), float(r['reward']), float(r['worst_drop_pct']), r['feasible'] == 'True')
                     for r in rows if r['run'] == run)
        chosen = json.load(open(folder / 'selected' / run / 'summary.json'))['chosen_episode']
        runs[seed] = (pts, chosen)
    return runs


# ---- 3. Draw one figure per agent ----
# Lines join the copies of one seed; failed copies get a cross, the chosen copy a big star.
for name, title, folder, prefix in AGENTS:
    runs = load(folder, prefix)
    fig, (ax_r, ax_d) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    for seed, color in zip(SEEDS, COLORS):
        pts, chosen = runs[seed]
        ep = [p[0] for p in pts]
        ax_r.plot(ep, [p[1] for p in pts], color=color, lw=1.5, label=f'Seed {seed}')
        ax_d.plot(ep, [p[2] for p in pts], color=color, lw=1.5)

        for e, rw, dr, ok in pts:
            marker = '*' if e == chosen else ('o' if ok else 'x')
            size = 220 if e == chosen else 30
            for ax, y in ((ax_r, rw), (ax_d, dr)):
                ax.scatter(e, y, marker=marker, s=size, color=color, zorder=3,
                           edgecolors='black' if e == chosen else None, linewidths=0.8)

    ax_d.axhline(DROP_LIMIT, color='black', ls='--', lw=1)
    ax_d.text(195, DROP_LIMIT * 1.08, '5% limit', va='bottom', fontsize=9)
    ax_d.set_yscale('symlog', linthresh=10)
    ax_d.set_yticks([0, 1, 2, 5, 10, 20, 50, 100])
    ax_d.set_yticklabels(['0', '1', '2', '5', '10', '20', '50', '100'])
    ax_d.set_ylim(-0.3, 100)

    ax_r.set_ylabel('Validation reward')
    ax_d.set_ylabel('Worst packet drop (%)')
    ax_d.set_xlabel('Saved copy (training episode)')
    ax_d.set_xticks(range(200, 601, 50))
    ax_r.set_title(f'Validation: {title}')
    for ax in (ax_r, ax_d):
        ax.grid(alpha=0.3)

    # Legend: seeds plus the 3 marker meanings.
    handles, labels = ax_r.get_legend_handles_labels()
    handles += [plt.scatter([], [], marker='*', s=150, color='grey', edgecolors='black'),
                plt.scatter([], [], marker='o', s=30, color='grey'),
                plt.scatter([], [], marker='x', s=30, color='grey')]
    labels += ['Chosen', 'Pass (drop ≤ 5%)', 'Fail (drop > 5%)']
    ax_r.legend(handles, labels, fontsize=8, ncol=2, loc='lower right')

    fig.tight_layout()
    fig.savefig(OUT / f'validation_{name}.png', dpi=150)
    plt.close(fig)
    print('saved', OUT / f'validation_{name}.png')


# ---- 4. Summary table: the chosen copy of every agent and seed ----
# Same data as the graphs. "Ep 600 pass?" shows what testing the last copy directly would have given.
rows = []
for name, title, folder, prefix in AGENTS:
    full = {r['run'] + '/' + r['episode']: r for r in csv.DictReader(open(folder / 'csv' / 'checkpoint_validation.csv'))}
    for seed in SEEDS:
        run = prefix + seed
        chosen = json.load(open(folder / 'selected' / run / 'summary.json'))['chosen_episode']
        c, last = full[f'{run}/{chosen}'], full[f'{run}/600']
        rows.append(dict(agent=title, seed=seed, chosen_episode=chosen,
                         reward=f"{float(c['reward']):.3f}",
                         drop_l0_3=f"{float(c['drop_pct_l0.3']):.2f}", drop_l0_7=f"{float(c['drop_pct_l0.7']):.2f}",
                         drop_l1_0=f"{float(c['drop_pct_l1.0']):.2f}",
                         chosen_pass='yes' if c['feasible'] == 'True' else 'NO',
                         ep600_worst_drop=f"{float(last['worst_drop_pct']):.2f}",
                         ep600_pass='yes' if last['feasible'] == 'True' else 'NO'))

with open(OUT / 'validation_summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

head = (f"{'Agent':<26}{'Seed':>6}{'Chosen ep':>10}{'Reward':>8}{'Drop 0.3':>10}{'Drop 0.7':>10}{'Drop 1.0':>10}"
        f"{'Pass':>6}{'Ep600 drop':>12}{'Ep600 pass':>12}")
lines = ['v19 validation: chosen copy per agent and seed (validation seed 90000, loads 0.3/0.7/1.0, 2 episodes each).',
         'Rule: drop <= 5% at every load, then highest reward. Drops in %; Ep600 drop = worst drop of the last copy.', '',
         head, '-' * len(head)]
for r in rows:
    lines.append(f"{r['agent']:<26}{r['seed']:>6}{r['chosen_episode']:>10}{r['reward']:>8}{r['drop_l0_3']:>10}"
                 f"{r['drop_l0_7']:>10}{r['drop_l1_0']:>10}{r['chosen_pass']:>6}{r['ep600_worst_drop']:>12}"
                 f"{r['ep600_pass']:>12}")
(OUT / 'validation_summary.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))


# ---- 5. The same table as a picture (to paste into Word / slides) ----
# Q-learning's 5 seeds are identical, so they share one row. Over-limit drops and "NO" are bold red;
# agents alternate white / light grey so the groups are easy to follow.
SHORT = {'Federated DDQN': 'Fed DDQN', 'Independent DDQN': 'Ind DDQN', 'Federated PPO (sampled)': 'Fed PPO (sampled)',
         'Federated PPO (greedy)': 'Fed PPO (greedy)', 'Federated Q-learning': 'Fed Q-learning'}
cols = ['Agent', 'Seed', 'Chosen\nepisode', 'Reward', 'Drop 0.3\n(%)', 'Drop 0.7\n(%)', 'Drop 1.0\n(%)', 'Pass',
        'Ep 600 worst\ndrop (%)', 'Ep 600\npass']
cells, groups = [], []
for r in rows:
    if r['agent'] == 'Federated Q-learning' and r['seed'] != SEEDS[0]:
        continue
    seed = 'all 5' if r['agent'] == 'Federated Q-learning' else r['seed']
    cells.append([SHORT[r['agent']], seed, r['chosen_episode'], r['reward'], r['drop_l0_3'], r['drop_l0_7'],
                  r['drop_l1_0'], r['chosen_pass'], r['ep600_worst_drop'], r['ep600_pass']])
    groups.append(list(SHORT).index(r['agent']))

fig, ax = plt.subplots(figsize=(11, 0.3 * (len(cells) + 2)))
ax.axis('off')
widths = [0.16] + [0.84 / (len(cols) - 1)] * (len(cols) - 1)  # wider first column for the agent names
tab = ax.table(cellText=cells, colLabels=cols, cellLoc='center', colWidths=widths, bbox=[0, 0, 1, 1])
tab.auto_set_font_size(False)
tab.set_fontsize(9)
for (i, j), cell in tab.get_celld().items():
    cell.set_edgecolor('#bbbbbb')
    if i == 0:
        cell.set_facecolor('#e6e6e6')
        cell.set_text_props(weight='bold')
        continue
    cell.set_facecolor('#ffffff' if groups[i - 1] % 2 == 0 else '#f3f3f3')
    text = cell.get_text().get_text()
    over = j in (4, 5, 6, 8) and float(text) > DROP_LIMIT
    if text == 'NO' or over:
        cell.set_text_props(color='#c00000', weight='bold')
ax.set_title('Validation: chosen copy per agent and seed', fontsize=11, weight='bold', pad=4)
fig.tight_layout()
fig.savefig(OUT / 'validation_summary_table.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print('saved', OUT / 'validation_summary_table.png')

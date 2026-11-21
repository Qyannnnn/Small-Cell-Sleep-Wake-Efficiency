#!/usr/bin/env python3
"""v19 vs v20 per agent: what the fair re-run (same start model, Q-learning 16-step, PPO block 500, shared FedAvg 2000)
changed in the test results. No new simulation: reads the saved summaries of both versions.

Sources
  test seeds : test-seeds-v19*/summary.txt (+ ppo-sampled-v19_20261108-1307/test-seeds-*/summary.txt for PPO sampled)
               test-seeds-v20*/summary.txt
  Milan week : ppo-sampled-v19_20261108-1307/combined-view/csv/milan_summary.csv, final-v20.../csv/milan_summary.csv
Usage : .venv/bin/python results/final-v20-fair_20261108-2312/analysis/compare_v19_v20.py
Output: analysis/compare_v19_v20.txt, csv/compare_v19_v20.csv, graphs/7-v19-vs-v20/compare_v19_v20_table.png
"""
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ---- 1. Where the data is ----
# The v19 PPO sampled tests live in their own re-selection folder; every other v19 number is in the v19 test folders.
FINAL = Path(__file__).resolve().parents[1]
R = FINAL.parent
V19_SAMPLED = R / 'ppo-sampled-v19_20261108-1307'
SETS = {  # test set -> (v19 folder, v19 PPO sampled folder, v20 folder)
    'random': (R / 'test-seeds-v19_20261104-1215', V19_SAMPLED / 'test-seeds-random', R / 'test-seeds-v20_20261108-2312'),
    'load0.3': (R / 'test-seeds-v19-load0.3_20261104-1215', V19_SAMPLED / 'test-seeds-load0.3', R / 'test-seeds-v20-load0.3_20261108-2312'),
    'load0.5': (R / 'test-seeds-v19-load0.5_20261104-1215', V19_SAMPLED / 'test-seeds-load0.5', R / 'test-seeds-v20-load0.5_20261108-2312'),
    'load1.0': (R / 'test-seeds-v19-load1.0_20261104-1215', V19_SAMPLED / 'test-seeds-load1.0', R / 'test-seeds-v20-load1.0_20261108-2312'),
}
MILAN = {'v19': V19_SAMPLED / 'combined-view' / 'csv' / 'milan_summary.csv', 'v20': FINAL / 'csv' / 'milan_summary.csv'}
AGENTS = ['fed-ddqn', 'fed-ppo-sampled', 'fed-ppo', 'fed-qlearning', 'ind-ddqn', 'always-active']
LABEL = {'fed-ddqn': 'Fed DDQN', 'fed-ppo-sampled': 'Fed PPO (sampled)', 'fed-ppo': 'Fed PPO (greedy)',
         'fed-qlearning': 'Fed Q-learning', 'ind-ddqn': 'Ind DDQN', 'always-active': 'Always ACTIVE'}


# ---- 2. Read one summary.txt ----
# One line per agent: saving, drop, number of test seeds over 5%, SBS EE and reward (means over the 5 models).
LINE = re.compile(r'^(\S+)\s+saving\s+(-?[\d.]+).*?drop\s+([\d.]+).*?mean drop > 5%: (\d+)\).*?SBS EE ([\d.]+).*?reward ([\d.]+)')


def read_summary(path, rename=None, only=None):
    out = {}
    for line in path.read_text().splitlines():
        m = LINE.match(line)
        if not m or (only and m.group(1) not in only):
            continue
        name = rename.get(m.group(1), m.group(1)) if rename else m.group(1)
        out[name] = dict(saving=float(m.group(2)), drop=float(m.group(3)), over5=int(m.group(4)),
                         ee=float(m.group(5)), reward=float(m.group(6)))
    return out


def test_set(name):
    v19_dir, v19_s, v20_dir = SETS[name]
    v19 = read_summary(v19_dir / 'summary.txt')
    v19.update(read_summary(v19_s / 'summary.txt', rename={'fed-ppo': 'fed-ppo-sampled'}, only={'fed-ppo'}))
    return {'v19': v19, 'v20': read_summary(v20_dir / 'summary.txt')}


# ---- 3. Milan week: mean of the 7 day means ----
# Same columns as the test sets where they exist (Milan has no "test seeds over 5%", it has slots over 5%).
def milan(path):
    rows = list(csv.DictReader(open(path)))
    out = {}
    for a in AGENTS:
        rs = [r for r in rows if r['method'] == a]
        if not rs:
            continue
        mean = lambda k: sum(float(r[k]) for r in rs) / len(rs)
        out[a] = dict(saving=mean('sbs_energy_saving_pct_mean'), drop=100 * mean('drop_rate_mean'),
                      over5=round(100 * mean('slots_over_5pct_drop_mean'), 1), ee=mean('ee_sbs_bit_per_j_mean') / 1e6,
                      reward=mean('reward_per_step_mean'))
    return out


data = {s: test_set(s) for s in SETS}
data['milan'] = {v: milan(p) for v, p in MILAN.items()}


# ---- 4. Text table and CSV ----
# One block per test; v19, v20 and the change for every agent. Missing = agent not tested in that version.
COLS = [('saving', 'Saving %', '{:.1f}'), ('drop', 'Drop %', '{:.2f}'), ('over5', '>5%', '{:g}'),
        ('ee', 'SBS EE', '{:.2f}'), ('reward', 'Reward', '{:.3f}')]
txt = ['v19 vs v20 per agent (means over the 5 tested models). v20 = fair re-run: same start model, Q-learning 16-step,',
       'PPO block 500, shared FedAvg every 2000 steps. Ind-DDQN and Always ACTIVE are the same models in both versions.',
       '">5%" = test seeds (of 150) with mean drop > 5%; for Milan = % of 10-min slots with drop > 5%.', '']
rows_csv = []
for test, block in data.items():
    txt.append(f'== {test}')
    txt.append(f"{'agent':18s}" + ''.join(f'{h + " v19":>13s}{h + " v20":>13s}' for _, h, _ in COLS))
    for a in AGENTS:
        o, n = block['v19'].get(a), block['v20'].get(a)
        if not (o or n):
            continue
        cells = ''
        for k, _, f in COLS:
            cells += f"{(f.format(o[k]) if o else '-'):>13s}{(f.format(n[k]) if n else '-'):>13s}"
        txt.append(f'{LABEL[a]:18s}' + cells)
        for v, d in (('v19', o), ('v20', n)):
            if d:
                rows_csv.append(dict(test=test, agent=a, version=v, **d))
    txt.append('')

(FINAL / 'analysis' / 'compare_v19_v20.txt').write_text('\n'.join(txt) + '\n')
with open(FINAL / 'csv' / 'compare_v19_v20.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
    w.writeheader()
    w.writerows(rows_csv)
print('\n'.join(txt))


# ---- 5. Table picture: random test seeds + Milan week ----
# The two tests people ask about first. Rows = agent x version; v20 rows shaded so the pairs are easy to read.
cols = ['Agent', 'Version', 'Saving\n(%)', 'Drop\n(%)', 'Seeds\n> 5%', 'SBS EE\n(Mbit/J)', 'Reward',
        'Milan\nsaving (%)', 'Milan\ndrop (%)', 'Milan\nreward']
cells, shade = [], []
for a in AGENTS:
    for v in ('v19', 'v20'):
        t, m = data['random'][v].get(a), data['milan'][v].get(a)
        if not t:
            continue
        cells.append([LABEL[a], v, f"{t['saving']:.1f}", f"{t['drop']:.2f}", str(t['over5']), f"{t['ee']:.2f}",
                      f"{t['reward']:.3f}", f"{m['saving']:.1f}" if m else '-', f"{m['drop']:.2f}" if m else '-',
                      f"{m['reward']:.3f}" if m else '-'])
        shade.append(v == 'v20')

fig, ax = plt.subplots(figsize=(12, 0.32 * (len(cells) + 2)))
ax.axis('off')
widths = [0.17, 0.08] + [0.75 / (len(cols) - 2)] * (len(cols) - 2)
tab = ax.table(cellText=cells, colLabels=cols, cellLoc='center', colWidths=widths, bbox=[0, 0, 1, 1])
tab.auto_set_font_size(False)
tab.set_fontsize(9)
for (i, j), cell in tab.get_celld().items():
    cell.set_edgecolor('#bbbbbb')
    if i == 0:
        cell.set_facecolor('#e6e6e6')
        cell.set_text_props(weight='bold')
        continue
    cell.set_facecolor('#eef4fb' if shade[i - 1] else '#ffffff')
    if shade[i - 1] and j == 1:
        cell.set_text_props(weight='bold')
ax.set_title('v19 vs v20: 150 test seeds (load 0.1-1) and Milan week', fontsize=11, weight='bold', pad=4)
out = FINAL / 'graphs' / '7-v19-vs-v20'
out.mkdir(parents=True, exist_ok=True)
fig.tight_layout()
fig.savefig(out / 'compare_v19_v20_table.png', dpi=200, bbox_inches='tight')
print('saved', out / 'compare_v19_v20_table.png')

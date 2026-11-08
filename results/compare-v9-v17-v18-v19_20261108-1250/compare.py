"""Compare v9, v17, v18 and v19 (energy saving and packet drop of each agent), from the saved results only.

Sources (summary.txt of each test-seed set; Milan from each final run):
  v9  (7 SBS x 2 users)            test-seeds-v9-wl3_*, final-v18.../analysis/milan_compare.txt (v9 rows)
  v17 (5 SBS, small MBS, 1-step)    test-seeds-v17_*  (no DDQN Milan run in v17)
  v18 (v17 + n-step 16, early stop) test-seeds-v18-all-agents_*, milan_compare.txt (5sbs rows)
  v19 (fixed 42 users, weights B)   test-seeds-v19_*, final-v19.../csv/milan_summary.csv
Number of test seeds differs: v9 and v19 150; v17 and v18 30 (random) / 10 (fixed loads) - written under each bar group.
Writes compare.txt, graphs/ddqn_by_version.png, graphs/all_agents_random_test.png.
Usage: python3 compare.py  (from this folder)"""
import csv, re
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE.parent
VERSIONS = ['v9', 'v17', 'v18', 'v19']
TESTS = {
    'v9': {'Random load': 'test-seeds-v9-wl3_20261022-2003', 'Load 0.3': 'test-seeds-v9-wl3-load0.3_20261024-1516',
           'Load 0.5': 'test-seeds-v9-wl3-load0.5_20261024-1516', 'Load 1.0': 'test-seeds-v9-wl3-load1.0_20261024-1516'},
    'v17': {'Random load': 'test-seeds-v17_20261103-0550', 'Load 0.3': 'test-seeds-v17-load0.3_20261103-0550',
            'Load 0.5': 'test-seeds-v17-load0.5_20261103-0550', 'Load 1.0': 'test-seeds-v17-load1.0_20261103-0550'},
    'v18': {'Random load': 'test-seeds-v18-all-agents_20261103-2335', 'Load 0.3': 'test-seeds-v18-all-agents-load0.3_20261103-2335',
            'Load 0.5': 'test-seeds-v18-all-agents-load0.5_20261103-2335', 'Load 1.0': 'test-seeds-v18-all-agents-load1.0_20261103-2335'},
    'v19': {'Random load': 'test-seeds-v19_20261104-1215', 'Load 0.3': 'test-seeds-v19-load0.3_20261104-1215',
            'Load 0.5': 'test-seeds-v19-load0.5_20261104-1215', 'Load 1.0': 'test-seeds-v19-load1.0_20261104-1215'},
}
LABEL = {'fed-ddqn': 'Federated DDQN', 'fed-ppo': 'Federated PPO', 'fed-qlearning': 'Federated Q-learning',
         'ind-ddqn': 'Independent DDQN', 'always-active': 'Always ACTIVE'}
COLOR = {'fed-ddqn': '#1f77b4', 'fed-ppo': '#2ca02c', 'fed-qlearning': '#9467bd', 'ind-ddqn': '#ff7f0e', 'always-active': '#555555'}
VCOL = {'v9': '#bdbdbd', 'v17': '#fdae6b', 'v18': '#6baed6', 'v19': '#08519c'}


# ---- read a test-seed summary.txt ----
# Returns method -> saving %, drop %, test seeds with drop > 5%, and the number of test seeds of that set.
def read_summary(folder):
    text = (RES / folder / 'summary.txt').read_text()
    n = int(re.match(r'(\d+) test seeds', text).group(1))
    out = {}
    for m, sav, drop, over in re.findall(r'^(\S+)\s+saving\s+([\d.]+).*?drop\s+([\d.]+).*?drop > 5%: (\d+)', text, re.M):
        out[m] = dict(saving=float(sav), drop=float(drop), over5=int(over), n=n)
    return out


tests = {v: {t: read_summary(f) for t, f in sets.items()} for v, sets in TESTS.items()}


# ---- Milan week: v9 and v18 from milan_compare.txt, v19 from its milan_summary.csv ----
# milan_compare.txt rows: network method runs left_out saving drop awake slots5 worst ("v9" / "5sbs" = v18).
milan = defaultdict(dict)
for line in (RES / 'final-v18-nstep16_20261103-1415' / 'analysis' / 'milan_compare.txt').read_text().splitlines():
    p = line.split()
    if len(p) == 9 and p[0] in ('v9', '5sbs') and p[1] in LABEL:
        milan['v9' if p[0] == 'v9' else 'v18'][p[1]] = dict(saving=float(p[4]), drop=float(p[5]))
rows = list(csv.DictReader(open(RES / 'final-v19-fixed42_20261104-1215' / 'csv' / 'milan_summary.csv')))
for m in LABEL:
    rs = [r for r in rows if r['method'] == m]
    if rs:
        milan['v19'][m] = dict(saving=np.mean([float(r['sbs_energy_saving_pct_mean']) for r in rs]),
                               drop=100 * np.mean([float(r['drop_rate_mean']) for r in rs]))


# ---- text table ----
txt = ['Federated DDQN by version: energy saving % / packet drop % / test seeds with drop > 5% (of N)', '']
cols = list(TESTS['v19']) + ['Milan week']
txt.append(f"{'version':8s}" + ''.join(f'{c:>26s}' for c in cols))
for v in VERSIONS:
    cells = []
    for t in TESTS[v]:
        d = tests[v][t]['fed-ddqn']
        cells.append(f"{d['saving']:5.1f} / {d['drop']:5.2f} / {d['over5']:3d} of {d['n']:3d}")
    mm = milan[v].get('fed-ddqn')
    cells.append(f"{mm['saving']:5.1f} / {mm['drop']:5.2f}" if mm else 'not run')
    txt.append(f'{v:8s}' + ''.join(f'{c:>26s}' for c in cells))
txt += ['', 'All agents, random-load test: saving % / drop % / test seeds with drop > 5%']
for v in VERSIONS:
    txt.append(f'-- {v} ({tests[v]["Random load"]["fed-ddqn"]["n"]} test seeds)')
    for m in LABEL:
        d = tests[v]['Random load'].get(m)
        if d:
            txt.append(f"   {LABEL[m]:22s} {d['saving']:5.1f} / {d['drop']:5.2f} / {d['over5']}")
(HERE / 'compare.txt').write_text('\n'.join(txt) + '\n')
print('\n'.join(txt))
(HERE / 'graphs').mkdir(exist_ok=True)


# ---- graph 1: Federated DDQN by version ----
# Top row energy saving, bottom row packet drop; one panel per test; bars = versions (missing = not run).
DCAP = 18
fig, axes = plt.subplots(2, len(cols), figsize=(16, 6.4), sharey='row')
for j, c in enumerate(cols):
    for i, v in enumerate(VERSIONS):
        d = milan[v].get('fed-ddqn') if c == 'Milan week' else tests[v][c]['fed-ddqn']
        if not d:
            axes[1, j].text(i, .2, 'not run', ha='center', fontsize=7, rotation=90)
            continue
        # Drop axis is capped at DCAP so small drops stay readable; a taller bar is cut and its value written on it.
        axes[0, j].bar(i, d['saving'], color=VCOL[v])
        axes[1, j].bar(i, min(d['drop'], DCAP), color=VCOL[v])
        cut = d['drop'] > DCAP
        axes[1, j].text(i, min(d['drop'], DCAP) - (1.6 if cut else -.25), f"{d['drop']:.1f}" + (' ↑' if cut else ''),
                        ha='center', fontsize=7.5, color='white' if cut else 'black', fontweight='bold' if cut else 'normal')
    for r in (0, 1):
        axes[r, j].set_xticks(range(len(VERSIONS)))
        axes[r, j].set_xticklabels(VERSIONS)
        axes[r, j].grid(axis='y', alpha=.3)
    axes[1, j].axhline(5, color='red', ls=':', lw=1.2)
    axes[0, j].set_title(c)
axes[0, 0].set_ylabel('Energy saving (%)')
axes[1, 0].set_ylabel('Packet drop (%)')
axes[1, 0].set_ylim(0, DCAP)
fig.suptitle('Federated DDQN by version (red dotted = QoS limit 5%)', fontsize=12)
fig.tight_layout()
fig.savefig(HERE / 'graphs' / 'ddqn_by_version.png', dpi=150)
plt.close(fig)


# ---- graph 2: every agent on the random-load test, by version ----
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
x = np.arange(len(VERSIONS))
ms = [m for m in LABEL if m != 'always-active']
w = .8 / len(ms)
for k, m in enumerate(ms):
    sav = [tests[v]['Random load'][m]['saving'] for v in VERSIONS]
    drp = [tests[v]['Random load'][m]['drop'] for v in VERSIONS]
    axes[0].bar(x + (k - 1.5) * w, sav, w * .95, color=COLOR[m], label=LABEL[m])
    axes[1].bar(x + (k - 1.5) * w, drp, w * .95, color=COLOR[m], label=LABEL[m])
axes[1].plot(x, [tests[v]['Random load']['always-active']['drop'] for v in VERSIONS], 'k_', ms=30, mew=2, label='Always ACTIVE')
axes[1].axhline(5, color='red', ls=':', lw=1.2, label='QoS limit 5%')
for ax, yl in [(axes[0], 'Energy saving (%)'), (axes[1], 'Packet drop (%)')]:
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v}\n({tests[v]['Random load']['fed-ddqn']['n']} test seeds)" for v in VERSIONS])
    ax.set_ylabel(yl)
    ax.grid(axis='y', alpha=.3)
axes[0].set_title('Energy saving')
axes[1].set_title('Packet drop')
axes[1].legend(fontsize=8)
fig.suptitle('Random-load test, load U(0.1, 1)', fontsize=12)
fig.tight_layout()
fig.savefig(HERE / 'graphs' / 'all_agents_random_test.png', dpi=150)
plt.close(fig)
print('written compare.txt, graphs/ddqn_by_version.png, graphs/all_agents_random_test.png')

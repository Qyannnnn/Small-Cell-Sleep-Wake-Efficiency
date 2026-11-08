#!/usr/bin/env python3
"""Side-by-side comparison of the methods (reward, energy, QoS, ...) from this run's CSV files.

Writes csv/comparison_overview.csv, csv/comparison_by_load.csv,
graphs/17_comparison_table.png and graphs/17b_comparison_by_load.png.
Usage: python3 make-comparison-table.py <final-run folder>   (run automatically by run-final-experiment.py)
"""
import csv, sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

F = Path(sys.argv[1])
METHODS = [('fed-ddqn', 'DF-DRL-ASM\n(federated DDQN)'), ('fed-ppo', 'Federated PPO'), ('fed-qlearning', 'Federated\nQ-learning'),
           ('ind-ddqn', 'Independent DDQN\n(no FedAvg)'), ('always-active', 'Always ACTIVE\n(baseline)')]
LOW = ['0.1', '0.3', '0.5', '1']
ALL = ['0.1', '0.3', '0.5', '1', '1.5', '2']
TAU = 5.0
GOOD, BAD, BEST = '#e3f1e6', '#f8e1df', '#cfe3f7'

summ = {(r['method'], r['load']): r for r in csv.DictReader(open(F / 'csv/evaluation_summary.csv'))}
byseed = list(csv.DictReader(open(F / 'csv/evaluation_by_seed.csv')))
milan = {(r['method'], r['day']): r for r in csv.DictReader(open(F / 'csv/milan_summary.csv'))}
conv = {r['method']: r for r in csv.DictReader(open(F / 'csv/convergence.csv'))}
days = sorted({d for _, d in milan})
METHODS = [x for x in METHODS if any(k[0] == x[0] for k in summ)]  # only the methods this run has
NSEED = max((int(float(r['seeds'])) for (mt, _), r in summ.items() if mt != 'always-active' and r.get('seeds')), default=3)
DAYS_TXT = ', '.join(days) if len(days) <= 3 else f'{days[0]} to {days[-1]}'


def m(method, load, key, scale=1.0):
    r = summ.get((method, load))
    return float(r[key + '_mean']) * scale if r and r.get(key + '_mean') not in (None, '') else np.nan


def mil(method, key, scale=1.0):
    vals = [float(milan[(method, d)][key + '_mean']) * scale for d in days if (method, d) in milan and milan[(method, d)].get(key + '_mean') not in (None, '')]
    return float(np.mean(vals)) if vals else np.nan


# column: (header, values per method, format, better = 'high'|'low'|None, is_drop)
over = []
for meth, _ in METHODS:
    worst = max((100 * float(r['drop_rate']) for r in byseed if r['method'] == meth and r['load'] in LOW), default=np.nan)
    drops = [m(meth, l, 'drop_rate', 100) for l in LOW]
    over.append(dict(
        method=meth,
        train_reward=float(conv[meth]['mean_reward_last100']) if meth in conv else np.nan,
        eval_reward=np.nanmean([m(meth, l, 'reward_per_step') for l in LOW]),
        saving=np.nanmean([m(meth, l, 'sbs_energy_saving_pct') for l in LOW]) if meth != 'always-active' else 0.0,
        ee=np.nanmean([m(meth, l, 'ee_sbs_bit_per_j', 1e-6) for l in LOW]),  # SBS EE (CP2 has no MBS power; user 8 Nov)
        drop=np.nanmean(drops),
        worst_drop=worst if meth != 'always-active' else max(drops),
        loads_ok=sum(d <= TAU for d in drops),
        delay=np.nanmean([m(meth, l, 'delay_ms') for l in LOW]),
        thr=np.nanmean([m(meth, l, 'throughput_mbps_per_sbs') for l in LOW]),
        sw=np.nanmean([m(meth, l, 'switches_per_sbs_per_s') for l in LOW]),
        m_saving=mil(meth, 'sbs_energy_saving_pct') if meth != 'always-active' else 0.0,
        m_net=mil(meth, 'network_energy_saving_pct') if meth != 'always-active' else 0.0,
        m_drop=mil(meth, 'drop_rate', 100),
        m_slots=mil(meth, 'slots_over_5pct_drop', 100),
        m_delay=mil(meth, 'delay_ms'),
        m_ee=mil(meth, 'ee_sbs_bit_per_j', 1e-6),
        m_reward=mil(meth, 'reward_per_step'),
    ))
with open(F / 'csv/comparison_overview.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(over[0])); w.writeheader()
    w.writerows([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in over])

COLS = [  # key, header, fmt, better, drop-check
    ('train_reward', 'Training reward\n(last 100 ep)', '{:.2f}', 'high', False),
    ('eval_reward', 'Test reward', '{:.2f}', 'high', False),
    ('saving', 'SBS energy\nsaving (%)', '{:.0f}', 'high', False),
    ('ee', 'SBS EE\n(Mbit/J)', '{:.2f}', 'high', False),
    ('drop', 'Packet drop\n(%, mean)', '{:.1f}', 'low', True),
    ('worst_drop', 'Drop, worst\nseed & load (%)', '{:.1f}', 'low', True),
    ('loads_ok', 'Loads with\ndrop ≤ 5% (of 4)', '{:d}', 'high', False),
    ('delay', 'Delay\n(ms)', '{:.1f}', 'low', False),
    ('thr', 'Throughput\n(Mbps/SBS)', '{:.1f}', 'high', False),
    ('sw', 'Mode switches\n(per SBS per s)', '{:.0f}', 'low', False),
]
MCOLS = [
    ('m_reward', 'Test reward', '{:.2f}', 'high', False),
    ('m_saving', 'SBS energy\nsaving (%)', '{:.0f}', 'high', False),
    ('m_net', 'Network saving\n(assumed MBS) (%)', '{:.0f}', 'high', False),
    ('m_ee', 'SBS EE\n(Mbit/J)', '{:.2f}', 'high', False),
    ('m_drop', 'Packet drop\n(%)', '{:.1f}', 'low', True),
    ('m_slots', '10-min slots with\ndrop > 5% (%)', '{:.0f}', 'low', False),
    ('m_delay', 'Delay\n(ms)', '{:.1f}', 'low', False),
]


def table(ax, cols, title, note):
    learners = [r for r in over if r['method'] != 'always-active']
    cells, colors = [], []
    for r in over:
        row, crow = [], []
        for key, _, fmt, better, is_drop in cols:
            v = r[key]
            txt = '-' if (isinstance(v, float) and np.isnan(v)) else fmt.format(int(v) if fmt == '{:d}' else v)
            c = 'white'
            vals = [x[key] for x in learners if not (isinstance(x[key], float) and np.isnan(x[key]))]
            if r['method'] != 'always-active' and better and vals:
                best = max(vals) if better == 'high' else min(vals)
                if v == best:
                    c = BEST
            if is_drop and not (isinstance(v, float) and np.isnan(v)):
                ok = v <= TAU
                txt += '  ✓' if ok else '  ✗'
                if c == 'white':
                    c = GOOD if ok else BAD
            row.append(txt); crow.append(c)
        cells.append(row); colors.append(crow)
    t = ax.table(cellText=cells, cellColours=colors, rowLabels=[lbl for _, lbl in METHODS], colLabels=[c[1] for c in cols],
                 loc='center', cellLoc='center', rowLoc='center')
    t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 2.6)
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor('#c8c8c8')
        if i == 0:
            cell.set_text_props(weight='bold', fontsize=9); cell.set_facecolor('#f2f2f2'); cell.set_height(cell.get_height() * 1.35)
        if j == -1:
            cell.set_text_props(weight='bold', fontsize=9.5); cell.set_facecolor('#f2f2f2')
    ax.set_title(title, fontsize=13, fontweight='bold', loc='left', pad=12)
    ax.text(0, -0.02, note, transform=ax.transAxes, fontsize=9, color='#555555', va='top')
    ax.axis('off')


fig, (a1, a2) = plt.subplots(2, 1, figsize=(17, 13), gridspec_kw=dict(height_ratios=[1, 1]))
table(a1, COLS, f'A. Synthetic traffic: mean over test loads 0.1, 0.3, 0.5, 1.0 (mean of {NSEED} training seeds)',
      'Blue = best learning method in the column.  Drop cells: ✓ meets the CP2 QoS limit (≤ 5%), ✗ exceeds it.  '
      'Loads 1.5 and 2.0 are shown per load in 17b.')
table(a2, MCOLS, f'B. Real Milan traffic: mean of {len(days)} days ({DAYS_TXT}), 144 ten-minute slots each (mean of {NSEED} training seeds)',
      'Network saving includes the MBS; CP2 gives no MBS power, so the simulator assumes the SBS power model for it.')
fig.suptitle(f'Method comparison - {F.name.split("_")[0]} (DF-DRL-ASM framework, same state, mask and reward for every agent)', fontsize=14, fontweight='bold', x=0.01, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(F / 'graphs/17_comparison_table.png', dpi=150); plt.close(fig)

# Per-load view: energy saving / drop for each method and load
rows_csv = []
cells, colors = [], []
for meth, _ in METHODS:
    row, crow = [], []
    for l in ALL:
        s = m(meth, l, 'sbs_energy_saving_pct') if meth != 'always-active' else 0.0
        d = m(meth, l, 'drop_rate', 100)
        worst = max((100 * float(r['drop_rate']) for r in byseed if r['method'] == meth and r['load'] == l), default=d)
        rows_csv.append(dict(method=meth, load=l, energy_saving_pct=round(s, 2), drop_pct_mean=round(d, 2), drop_pct_worst_seed=round(worst, 2),
                             reward=round(m(meth, l, 'reward_per_step'), 4)))
        row.append(f'{s:.0f}% saved\n{d:.1f}% drop ' + ('✓' if d <= TAU else '✗'))
        crow.append(GOOD if d <= TAU else BAD)
    for day in days:
        s = float(milan[(meth, day)]['sbs_energy_saving_pct_mean']) if meth != 'always-active' else 0.0
        d = 100 * float(milan[(meth, day)]['drop_rate_mean'])
        rows_csv.append(dict(method=meth, load=f'milan-{day}', energy_saving_pct=round(s, 2), drop_pct_mean=round(d, 2), drop_pct_worst_seed='',
                             reward=round(float(milan[(meth, day)]['reward_per_step_mean']), 4)))
        row.append(f'{s:.0f}% saved\n{d:.1f}% drop ' + ('✓' if d <= TAU else '✗'))
        crow.append(GOOD if d <= TAU else BAD)
    cells.append(row); colors.append(crow)
with open(F / 'csv/comparison_by_load.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows_csv[0])); w.writeheader(); w.writerows(rows_csv)
fig, ax = plt.subplots(figsize=(max(17, 1.75 * (len(ALL) + len(days)) + 3), 6.5))
t = ax.table(cellText=cells, cellColours=colors, rowLabels=[lbl for _, lbl in METHODS],
             colLabels=[f'Load {l}' for l in ALL] + [f'Milan {d[5:]}' for d in days], loc='center', cellLoc='center', rowLoc='center')
t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 3.4)
for (i, j), cell in t.get_celld().items():
    cell.set_edgecolor('#c8c8c8')
    if i == 0 or j == -1:
        cell.set_text_props(weight='bold', fontsize=9.5); cell.set_facecolor('#f2f2f2')
ax.axis('off')
ax.set_title(f'Energy saving vs always ACTIVE and packet drop per test scenario (mean of {NSEED} seeds); ✓ drop ≤ 5%, ✗ above',
             fontsize=13, fontweight='bold', loc='left')
fig.tight_layout(); fig.savefig(F / 'graphs/17b_comparison_by_load.png', dpi=150); plt.close(fig)
print('wrote csv/comparison_overview.csv, csv/comparison_by_load.csv, graphs/17_comparison_table.png, graphs/17b_comparison_by_load.png')

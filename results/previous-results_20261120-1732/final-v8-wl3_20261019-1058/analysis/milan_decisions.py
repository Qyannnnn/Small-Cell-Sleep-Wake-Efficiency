"""What a trained agent decides on real Milan traffic, slot by slot (greedy policy, epsilon = 0).
For one cell (SBS) on one day: the real Milan load of its square, the share of its 128 decisions per slot in
ACTIVE / SM1 / SM2 / SM3, its power against always-ACTIVE, and its packet drop.
Usage: python3 analysis/milan_decisions.py [day] [sbs] [seed]   (defaults 2013-11-06 0 13; run from this folder)
Writes graphs/15d_milan_decisions_<day>_sbs<sbs>.png and analysis/milan_decisions_<day>_sbs<sbs>.csv."""
import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
DAY = sys.argv[1] if len(sys.argv) > 1 else '2013-11-06'
SBS = sys.argv[2] if len(sys.argv) > 2 else '0'
SEED = sys.argv[3] if len(sys.argv) > 3 else '13'
METHODS = [('fed-ddqn', 'Federated DDQN (DF-DRL-ASM)'), ('fed-ppo', 'Federated PPO')]
MODES = [('action_active', 'ACTIVE', '#d95f02'), ('action_sm1', 'SM1 (light sleep)', '#c6dbef'),
         ('action_sm2', 'SM2', '#6baed6'), ('action_sm3', 'SM3 (deep sleep)', '#08519c')]
STEP_S = 0.001


def rows(name):
    p = os.path.join(ROOT, 'evaluation', name, 'episodes.csv')
    return [r for r in csv.DictReader(open(p)) if r['agent'] == SBS]


base = {r['time']: r for r in rows(f'always-active-lmilan-{DAY}')}
data = {m: {r['time']: r for r in rows(f'{m}-seed{SEED}-lmilan-{DAY}')} for m, _ in METHODS}
times = sorted(base)
hours = np.array([int(t[11:13]) + int(t[14:16]) / 60 for t in times])
power = lambda r: float(r['modeled_energy_j']) / (float(r['steps']) * STEP_S)
drop = lambda r: 100 * float(r['dropped_packets']) / max(1, float(r['dropped_packets']) + float(r['delivered_packets']))

fig, axes = plt.subplots(4, 2, figsize=(15, 10.5), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.4, 1.2, 1]))
out = []
for c, (m, label) in enumerate(METHODS):
    d = data[m]
    load = [float(base[t]['sbs_load']) for t in times]
    ax = axes[0, c]
    ax.fill_between(hours, load, step='mid', color='#9aa0a6', alpha=.7, lw=0)
    ax.set_ylabel('Milan load\n(this cell)'); ax.set_title(label, fontsize=12, fontweight='bold'); ax.grid(alpha=.3)
    ax = axes[1, c]
    bottom = np.zeros(len(times))
    for key, name, col in MODES:
        share = np.array([100 * float(d[t][key]) / float(d[t]['steps']) for t in times])
        ax.bar(hours, share, width=10 / 60, bottom=bottom, color=col, label=name, align='edge', lw=0)
        bottom += share
    ax.set_ylabel('Agent decisions\n(% of 128 per slot)'); ax.set_ylim(0, 100); ax.grid(alpha=.3, axis='y')
    if c == 0:
        ax.legend(fontsize=8, ncol=4, loc='lower left', bbox_to_anchor=(0, 1.0), frameon=False)
    ax = axes[2, c]
    pa = [power(d[t]) for t in times]; pb = [power(base[t]) for t in times]
    ax.plot(hours, pb, color='#555555', ls='--', lw=1.5, label=f'Always ACTIVE (day mean {np.mean(pb):.1f} W)')
    ax.plot(hours, pa, color='#1f77b4' if m == 'fed-ddqn' else '#2ca02c', lw=1.6,
            label=f'{label.split(" (")[0]} (day mean {np.mean(pa):.1f} W, {100 * (1 - np.mean(pa) / np.mean(pb)):.0f}% saved)')
    ax.set_ylabel('Power of this cell (W)'); ax.grid(alpha=.3); ax.legend(fontsize=8, loc='upper left')
    ax = axes[3, c]
    dr = [drop(d[t]) for t in times]
    ax.bar(hours, dr, width=10 / 60, align='edge', color='#c0392b', lw=0)
    ax.axhline(5, ls='--', color='black', lw=1)
    ax.text(0.2, 5.3, 'QoS limit 5%', fontsize=8)
    ax.set_ylabel('Packet drop (%)'); ax.set_xlabel('Hour of day (Milan local time)'); ax.grid(alpha=.3)
    ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3))
    for t, ld, p_a, p_b, x in zip(times, load, pa, pb, dr):
        r = d[t]
        out.append(dict(method=m, seed=SEED, sbs=SBS, time=t, milan_load=ld,
                        **{name.split(' ')[0]: round(100 * float(r[key]) / float(r['steps']), 1) for key, name, _ in MODES},
                        power_w=round(p_a, 3), always_active_power_w=round(p_b, 3), drop_pct=round(x, 2)))
ymax = max(max(a.get_ylim()[1] for a in axes[2]), 1); [a.set_ylim(0, ymax) for a in axes[2]]
dmax = max(max(a.get_ylim()[1] for a in axes[3]), 6); [a.set_ylim(0, dmax) for a in axes[3]]
fig.suptitle(f'Trained agents on real Milan traffic, {DAY}, small cell {SBS} (training seed {SEED}, greedy policy: no exploration)',
             fontsize=13, fontweight='bold')
fig.tight_layout(rect=(0, 0, 1, 0.97))
name = f'15d_milan_decisions_{DAY}_sbs{SBS}'
fig.savefig(os.path.join(ROOT, 'graphs', name + '.png'), dpi=140)
with open(os.path.join(ROOT, 'analysis', f'milan_decisions_{DAY}_sbs{SBS}.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print('written', name)
for m, _ in METHODS:
    print(m, 'example slots:')
    for t in ('2013-11-06 03:00', '2013-11-06 09:00', '2013-11-06 14:00', '2013-11-06 21:00'):
        r = next((o for o in out if o['method'] == m and o['time'] == t.replace('2013-11-06', DAY)), None)
        if r:
            print('  ', r)

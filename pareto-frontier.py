"""Pareto frontier of energy saving against QoS over every trained grid model (supervisor request).

Each dot is one trained model (grid combination x training seed, federated, 370 episodes) evaluated greedily on the
same validation traffic (seed 1000, loads 0.1, 0.3, 0.7, 1.0, 2 episodes each). Objectives, mean over those loads:
  energy saving (%) = 1 - SBS power / always-ACTIVE power on the same traffic   (maximise)
  packet drop (%)   = dropped / (delivered + dropped)                            (minimise)
  delay (ms)        = mean delivered-packet delay                                (minimise)
A model is on the frontier when no other model saves at least as much energy with no more drop (or delay) and is
strictly better in one of them. The reward weights decide which point of this frontier training aims for.

Usage: python3 pareto-frontier.py --grids results/grid-v5-qos_<t> results/grid-v6-ppo-lowwl_<t> results/grid-v9-fair_<t>
       [--chosen results/grid-v9-wl3_<t>/best.json ...]
Writes <output>/csv/pareto_points.csv, summary.txt, graphs/22_pareto_*.png"""
import argparse, csv, json, re, statistics as st, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import code_version

HERE = Path(__file__).resolve().parent
LOADS = ['0.1', '0.3', '0.7', '1']
AGENT = {'ddqn': 'DDQN', 'ppo': 'PPO', 'qlearning': 'Q-learning'}
COLOR = {'ddqn': '#1f77b4', 'ppo': '#2ca02c', 'qlearning': '#9467bd'}
MARK = {1.0: 'v', 2.0: '<', 3.0: 'o', 6.0: 's', 10.0: 'D'}

ap = argparse.ArgumentParser()
ap.add_argument('--grids', nargs='+', type=Path, required=True)
ap.add_argument('--chosen', nargs='*', type=Path, default=[], help='best.json files whose choices are highlighted')
ap.add_argument('--output', type=Path)
args = ap.parse_args()
OUT = (args.output or HERE / 'results' / f'pareto_{time.strftime("%Y%m%d-%H%M")}').resolve()
for sub in ('csv', 'graphs'):
    (OUT / sub).mkdir(parents=True, exist_ok=True)
code_version.write(OUT)


def load_metrics(ev):
    """power per SBS (W), drop %, delay (ms) of one evaluation folder (episodes.csv: one row per SBS per episode)."""
    rows = list(csv.DictReader(open(ev / 'episodes.csv')))
    steps = sum(int(r['steps']) for r in rows)
    energy = sum(float(r['modeled_energy_j']) for r in rows)
    deliv = sum(int(float(r['delivered_packets'])) for r in rows); drop = sum(int(float(r['dropped_packets'])) for r in rows)
    delay = sum(float(r['mean_delivered_delay_ms']) * int(float(r['delivered_packets'])) for r in rows) / max(1, deliv)
    return dict(power=energy / (steps * 0.001), drop=100 * drop / max(1, deliv + drop), delay=delay)


points = []
for g in args.grids:
    g = g.resolve()
    base = {l: load_metrics(g / 'baseline' / f'eval-l{l}') for l in LOADS}
    for tr in sorted(g.glob('*/*/seed*/train')) + sorted(g.glob('*/*/train')):
        run = tr.parent
        if not all((run / f'eval-l{l}' / 'episodes.csv').exists() for l in LOADS):
            continue
        rel = run.relative_to(g).parts
        algo, combo = rel[0], rel[1]
        seed = rel[2][4:] if len(rel) > 2 else json.loads((tr / 'config.json').read_text()).get('seed')
        m = {l: load_metrics(run / f'eval-l{l}') for l in LOADS}
        wl = float(re.search(r'wl([\d.]+)', combo).group(1)) if 'wl' in combo else float(json.loads((tr / 'config.json').read_text())['weights'][2])
        points.append(dict(_inode=(tr / 'summary.json').stat().st_ino, grid=g.name, algo=algo, combo=combo, seed=seed, w_loss=wl,
                           saving_pct=st.mean(100 * (1 - m[l]['power'] / base[l]['power']) for l in LOADS),
                           drop_pct=st.mean(m[l]['drop'] for l in LOADS), worst_load_drop_pct=max(m[l]['drop'] for l in LOADS),
                           delay_ms=st.mean(m[l]['delay'] for l in LOADS)))

# the same trained model can sit in several grid folders under different combination names (v9 hard-linked identical
# v5 runs): keep one per trained model (same inode of its train/summary.json), under the name of the latest grid given
uniq = {}
for p in points:
    uniq[p.pop('_inode')] = p
points = list(uniq.values())


def frontier(pts, cost):
    """Non-dominated points: maximise saving, minimise cost."""
    out = []
    for p in pts:
        if not any(q is not p and q['saving_pct'] >= p['saving_pct'] and q[cost] <= p[cost] and
                   (q['saving_pct'] > p['saving_pct'] or q[cost] < p[cost]) for q in pts):
            out.append(p)
    return sorted(out, key=lambda p: p[cost])


chosen = set()
for b in args.chosen:
    for algo, v in json.loads(b.read_text())['best'].items():
        chosen.add((algo, v['name'] if 'name' in v else v.get('combo')))
for p in points:
    p['chosen'] = (p['algo'], p['combo']) in chosen
for cost in ('drop_pct', 'delay_ms'):
    front = frontier(points, cost)
    for p in points:
        p[f'on_front_{cost}'] = p in front
with open(OUT / 'csv' / 'pareto_points.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(points[0])); w.writeheader(); w.writerows(points)

txt = [f'{len(points)} trained models from {", ".join(g.name for g in args.grids)}; validation traffic seed 1000, loads {LOADS}.', '']
for cost, unit in (('drop_pct', '% drop'), ('delay_ms', 'ms delay')):
    txt.append(f'== Frontier: energy saving vs {unit} (all agents together)')
    for p in frontier(points, cost):
        txt.append(f"  {AGENT[p['algo']]:10s} {p['combo']:32s} seed {str(p['seed']):6s} w_L {p['w_loss']:g}: saving {p['saving_pct']:5.1f}%  "
                   f"drop {p['drop_pct']:5.2f}%  delay {p['delay_ms']:5.2f} ms{'  (chosen)' if p['chosen'] else ''}")
    txt.append('')
txt.append('== Share of each agent on the drop frontier, and its best saving with mean drop <= 2% / <= 5%')
fr = frontier(points, 'drop_pct')
for a in AGENT:
    pa = [p for p in points if p['algo'] == a]
    b2 = max((p['saving_pct'] for p in pa if p['drop_pct'] <= 2), default=float('nan'))
    b5 = max((p['saving_pct'] for p in pa if p['drop_pct'] <= 5), default=float('nan'))
    txt.append(f"  {AGENT[a]:10s} {len(pa):3d} models, {sum(p['algo'] == a for p in fr):2d} on the frontier; best saving at drop <= 2%: {b2:5.1f}%, at <= 5%: {b5:5.1f}%")
(OUT / 'summary.txt').write_text('\n'.join(txt) + '\n')
print('\n'.join(txt))

for cost, xlabel, fname in (('drop_pct', 'Packet drop (%, mean over loads 0.1-1.0)', '22_pareto_saving_vs_drop.png'),
                            ('delay_ms', 'Delay (ms, mean over loads 0.1-1.0)', '22_pareto_saving_vs_delay.png')):
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    for a in AGENT:
        for wl in sorted({p['w_loss'] for p in points}):
            pa = [p for p in points if p['algo'] == a and p['w_loss'] == wl]
            if pa:
                ax.scatter([p[cost] for p in pa], [p['saving_pct'] for p in pa], color=COLOR[a], marker=MARK.get(wl, 'o'), s=34,
                           alpha=.75, edgecolor='white', linewidth=.6, label=f'{AGENT[a]}, w_L {wl:g}')
    fr = frontier(points, cost)
    ax.step([p[cost] for p in fr], [p['saving_pct'] for p in fr], where='post', color='black', lw=1.6, label='Pareto frontier (all agents)')
    ch = [p for p in points if p['chosen']]
    if ch:
        ax.scatter([p[cost] for p in ch], [p['saving_pct'] for p in ch], s=150, facecolor='none', edgecolor='red', lw=1.6,
                   label='Chosen by the grid rule\n(one ring per training seed)')
    top = max(p['saving_pct'] for p in points) + 4
    if cost == 'drop_pct':
        ax.set_xscale('symlog', linthresh=1, linscale=1.5); ax.set_xlim(0, max(p[cost] for p in points) * 1.15)
        ticks = [0, .25, .5, 1, 2, 5, 10, 20]
        ax.set_xticks(ticks); ax.set_xticklabels([f'{t:g}' for t in ticks])
        ax.axvline(5, color='red', ls=':', lw=1.2); ax.text(5.15, top - 3, 'CP2 QoS\nlimit 5%', color='red', fontsize=8, va='top')
        ax.axvline(2, color='orange', ls=':', lw=1.2); ax.text(2.06, top - 3, 'grid\nrule 2%', color='darkorange', fontsize=8, va='top')
    ax.set_ylim(-3, top)
    ax.set_xlabel(xlabel); ax.set_ylabel('SBS energy saving vs always ACTIVE (%)'); ax.grid(alpha=.3)
    ax.set_title(f'Energy saving against {"packet drop" if cost == "drop_pct" else "delay"}: {len(points)} trained models '
                 f'(one dot per model; up and left is better)', fontsize=10)
    ax.legend(fontsize=7.5, ncol=1, loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False)
    fig.tight_layout(); fig.savefig(OUT / 'graphs' / fname, dpi=150); plt.close(fig)
print(f'written {OUT}')

"""Multi-objective Pareto views (supervisor request): the five CP2 reward terms side by side, and a 3D frontier.

1. Parallel coordinates ("5D"): one vertical axis per reward term - energy E, throughput R, packet loss L, delay D,
   switching C - and a last axis for the total reward. Every trained model of the given final runs is one line joining
   its values; up is better on every axis (L, D, C are flipped). Models not dominated on the five terms together
   (higher E and R, lower L, D and C) are drawn bold; the rest faint. Values are exact means of the logged terms on the
   synthetic test (loads 0.1, 0.3, 0.5, 1.0, seed 90000, 3 episodes each; same traffic for every model).
2. 3D frontier: energy saving x packet drop x delay of every grid model (csv/pareto_points.csv of pareto-frontier.py),
   with a quadratic surface fitted through the 3D-non-dominated models.

Usage: python3 pareto-multi.py --finals results/final-v7-.. results/final-v8-wl3_.. ... --grid-points results/pareto-grids-v5-v9_<t>/csv/pareto_points.csv
       [--output results/pareto-grids-v5-v9_<t>]
Writes <output>/csv/pareto_terms_models.csv, graphs/23_pareto_parallel_terms.png, graphs/24_pareto_3d.png, summary_multi.txt"""
import argparse, csv, importlib.util, json, statistics as st, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('pem', HERE / 'plot-episode-metrics.py'); pem = importlib.util.module_from_spec(spec)
sys.modules['pem'] = pem; spec.loader.exec_module(pem)
LOADS = ['0.1', '0.3', '0.5', '1']
AGENT = {'fed-ddqn': 'Federated DDQN', 'ind-ddqn': 'Independent DDQN', 'fed-ppo': 'Federated PPO', 'fed-qlearning': 'Federated Q-learning'}
TERMS = [('E', 'Energy E', +1), ('R', 'Throughput R', +1), ('L', 'Packet loss L', -1), ('D', 'Delay D', -1), ('C', 'Switching C', -1)]

ap = argparse.ArgumentParser()
ap.add_argument('--finals', nargs='+', type=Path, required=True)
ap.add_argument('--grid-points', type=Path, help='pareto_points.csv of pareto-frontier.py (grid models); without it the 3D grid frontier is skipped')
ap.add_argument('--output', type=Path, required=True)
args = ap.parse_args()
OUT = args.output.resolve()
for sub in ('csv', 'graphs'):
    (OUT / sub).mkdir(parents=True, exist_ok=True)

# ---------- 1. exact reward terms per trained model on the synthetic test ----------
jobs, meta = [], {}
for F in args.finals:
    F = F.resolve()
    hyper = json.loads((F / 'experiment.json').read_text())['hyper']
    for tr in sorted(p for p in (F / 'training').glob('*-seed*') if p.is_dir() and (p / 'summary.json').exists()):
        method, seed = tr.name.rsplit('-seed', 1)
        h = hyper[method]; wl = float(h[h.index('--weights') + 3])
        key = (tr / 'summary.json').stat().st_ino  # same trained model hard-linked into several finals counts once
        if key in meta:
            continue
        meta[key] = dict(run=F.name.split('_')[0], method=method, seed=seed, w_loss=wl)
        for l in LOADS:
            jobs.append((f'{key}|{l}', seed, F / 'evaluation' / f'{method}-seed{seed}-l{l}', None))
    if not any(m.get('baseline') for m in meta.values()):
        meta['aa'] = dict(run=F.name.split('_')[0], method='always-active', seed='-', w_loss=float('nan'), baseline=True)
        for l in LOADS:
            jobs.append((f'aa|{l}', '-', F / 'evaluation' / f'always-active-l{l}', None))
with ProcessPoolExecutor(20) as ex:
    res = list(ex.map(pem.per_episode, jobs))
acc = defaultdict(list)
for job, rows in zip(jobs, res):
    key, l = job[0].split('|')
    acc[key].append({k: st.mean(float(r[k]) for r in rows) for k in ['E', 'R', 'L', 'D', 'C', 'reward_cp2', 'sbs_power_w', 'drop_pct', 'delay_ms', 'switches_per_sbs_per_s']})
models = []
for key, per_load in acc.items():
    m = dict(meta[int(key)] if key != 'aa' else meta['aa'])
    m.update({k: st.mean(d[k] for d in per_load) for k in per_load[0]})
    models.append(m)
aa = next(m for m in models if m['method'] == 'always-active')
for m in models:
    m['saving_pct'] = 100 * (1 - m['sbs_power_w'] / aa['sbs_power_w'])


def dominated(p, q):  # q dominates p on the five terms
    ge = all((q[k] - p[k]) * s >= 0 for k, _, s in TERMS)
    gt = any((q[k] - p[k]) * s > 0 for k, _, s in TERMS)
    return ge and gt


learn = [m for m in models if m['method'] != 'always-active']
for m in models:
    m['pareto_5terms'] = not any(dominated(m, q) for q in models if q is not m)
with open(OUT / 'csv' / 'pareto_terms_models.csv', 'w', newline='') as f:
    keys = [k for k in models[0] if k != 'baseline']
    w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(models)

# parallel coordinates
AX = TERMS + [('reward_cp2', 'Total reward\n(CP2 weights)', +1)]
lo = {k: min(m[k] for m in models) for k, _, _ in AX}; hi = {k: max(m[k] for m in models) for k, _, _ in AX}


def y(m, k, s):
    v = (m[k] - lo[k]) / (hi[k] - lo[k] or 1)
    return v if s > 0 else 1 - v


fig, ax = plt.subplots(figsize=(13, 6.6))
xs = np.arange(len(AX))
for m in sorted(models, key=lambda m: m['pareto_5terms']):
    ys = [y(m, k, s) for k, _, s in AX]
    if m['method'] == 'always-active':
        ax.plot(xs, ys, color='black', ls='--', lw=2.2, zorder=5)
    elif m['pareto_5terms']:
        ax.plot(xs, ys, color=pem.COLOR[m['method']], lw=1.8, alpha=.9, zorder=4)
    else:
        ax.plot(xs, ys, color=pem.COLOR[m['method']], lw=.8, alpha=.18, zorder=2)
for i, (k, lab, s) in enumerate(AX):
    ax.axvline(i, color='#444', lw=1)
    top, bot = (hi[k], lo[k]) if s > 0 else (lo[k], hi[k])
    ax.text(i, 1.035, f'{top:.3f}', ha='center', fontsize=8); ax.text(i, -.05, f'{bot:.3f}', ha='center', va='top', fontsize=8)
ax.set_xticks(xs); ax.set_xticklabels([f'{lab}\n({"higher" if s > 0 else "lower"} is better)' for _, lab, s in AX], fontsize=9)
ax.xaxis.set_ticks_position('top'); ax.xaxis.set_label_position('top'); ax.tick_params(axis='x', pad=18)
ax.set_yticks([]); ax.set_ylim(-.1, 1.1); ax.set_xlim(-.25, len(AX) - .75)
for s_ in ('left', 'right', 'bottom', 'top'):
    ax.spines[s_].set_visible(False)
from matplotlib.lines import Line2D
hand = [Line2D([], [], color=pem.COLOR[a], lw=2, label=AGENT[a]) for a in AGENT] + \
       [Line2D([], [], color='black', ls='--', lw=2, label='Always ACTIVE'),
        Line2D([], [], color='grey', lw=2, label='bold = not dominated on the 5 terms'),
        Line2D([], [], color='grey', lw=.8, alpha=.4, label='faint = dominated')]
ax.legend(handles=hand, loc='lower center', bbox_to_anchor=(.5, -.2), ncol=4, fontsize=8.5, frameon=False)
n_runs = sorted({m['run'] for m in learn})
fig.suptitle(f'Each reward term on its own axis: {len(learn)} trained models from {", ".join(n_runs)} (one line per model)\n'
             'synthetic test, loads 0.1-1.0; every axis oriented so that up is better', fontsize=10.5, y=.995)
fig.tight_layout(); fig.savefig(OUT / 'graphs' / '23_pareto_parallel_terms.png', dpi=150, bbox_inches='tight'); plt.close(fig)

# ---------- 1b. all five objectives in one 3D picture: 3 axes + colour + size ----------
# x energy saving, y packet drop, z delay (the three that trade most), colour = switching, size = throughput
fig = plt.figure(figsize=(11.5, 8.4)); ax5 = fig.add_subplot(111, projection='3d')
nd = [m for m in learn if m['pareto_5terms']]; dm = [m for m in learn if not m['pareto_5terms']]
ax5.scatter([m['saving_pct'] for m in dm], [m['drop_pct'] for m in dm], [m['delay_ms'] for m in dm], color='#bbbbbb', s=10, alpha=.5,
            label=f'dominated ({len(dm)})')
thr_all = np.array([m['R'] for m in nd])
sw = [m['switches_per_sbs_per_s'] for m in nd]; norm = matplotlib.colors.Normalize(min(sw), max(sw))
mk = {'fed-ddqn': 'o', 'ind-ddqn': 'D', 'fed-ppo': '^', 'fed-qlearning': 's'}  # shape = agent
for meth, marker in mk.items():
    sel = [m for m in nd if m['method'] == meth]
    if not sel:
        continue
    thr = np.array([m['R'] for m in sel]); size = 30 + 220 * (thr - thr_all.min()) / (np.ptp(thr_all) or 1)
    sc = ax5.scatter([m['saving_pct'] for m in sel], [m['drop_pct'] for m in sel], [m['delay_ms'] for m in sel], marker=marker,
                     c=[m['switches_per_sbs_per_s'] for m in sel], cmap='RdYlGn_r', norm=norm, s=size, edgecolor='black', linewidth=.5,
                     depthshade=False, label=f'{AGENT[meth]}: {len(sel)} not dominated')
ax5.scatter([aa['saving_pct']], [aa['drop_pct']], [aa['delay_ms']], marker='*', s=220, color='black', label='Always ACTIVE')
cb = fig.colorbar(sc, ax=ax5, shrink=.6, pad=.1); cb.set_label('Switching (mode changes per SBS per s), 4th objective')
ax5.set_xlabel('SBS energy saving (%)'); ax5.set_ylabel('Packet drop (%)'); ax5.set_zlabel('Delay (ms)')
ax5.view_init(elev=20, azim=-60)
ax5.set_title('All five reward objectives in one picture: 3 axes + colour (switching) + dot size (throughput R, bigger = more)\n'
              f'{len(learn)} final models, synthetic test loads 0.1-1.0; shape = agent; grey = dominated models',
              fontsize=10)
ax5.legend(loc='upper left', fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT / 'graphs' / '25_pareto_5objectives_3d.png', dpi=150); plt.close(fig)

# ---------- 2. 3D frontier over the grid models ----------
if args.grid_points:
    pts = list(csv.DictReader(open(args.grid_points)))
    for p in pts:
        for k in ('saving_pct', 'drop_pct', 'delay_ms'):
            p[k] = float(p[k])


    def dom3(p, q):
        ge = q['saving_pct'] >= p['saving_pct'] and q['drop_pct'] <= p['drop_pct'] and q['delay_ms'] <= p['delay_ms']
        gt = q['saving_pct'] > p['saving_pct'] or q['drop_pct'] < p['drop_pct'] or q['delay_ms'] < p['delay_ms']
        return ge and gt


    front = [p for p in pts if not any(dom3(p, q) for q in pts if q is not p)]
    X = np.array([[p['drop_pct'], p['delay_ms']] for p in front]); Z = np.array([p['saving_pct'] for p in front])
    A = np.c_[np.ones(len(X)), X[:, 0], X[:, 1], X[:, 0] ** 2, X[:, 1] ** 2, X[:, 0] * X[:, 1]]
    coef, *_ = np.linalg.lstsq(A, Z, rcond=None)
    r2 = 1 - np.sum((A @ coef - Z) ** 2) / np.sum((Z - Z.mean()) ** 2)
    GC = {'ddqn': '#1f77b4', 'ppo': '#2ca02c', 'qlearning': '#9467bd'}
    fig = plt.figure(figsize=(11, 8.2)); ax3 = fig.add_subplot(111, projection='3d')
    gx, gy = np.meshgrid(np.linspace(0, X[:, 0].max(), 30), np.linspace(X[:, 1].min(), X[:, 1].max(), 30))
    gz = coef[0] + coef[1] * gx + coef[2] * gy + coef[3] * gx ** 2 + coef[4] * gy ** 2 + coef[5] * gx * gy
    # draw the fit only near frontier models (no extrapolation into empty corners): distance in axis-range units
    sx, sy = np.ptp(X[:, 0]) or 1, np.ptp(X[:, 1]) or 1
    near = np.min(np.hypot((gx[..., None] - X[:, 0]) / sx, (gy[..., None] - X[:, 1]) / sy), axis=-1) < 0.12
    gz = np.where(near, np.clip(gz, -5, 70), np.nan)
    surf = ax3.plot_surface(gx, gy, gz, cmap='viridis', alpha=.35, edgecolor=(.3, .3, .3, .3), linewidth=.3, vmin=0, vmax=60)
    for a, lab in (('ddqn', 'DDQN'), ('ppo', 'PPO'), ('qlearning', 'Q-learning')):
        pa = [p for p in pts if p['algo'] == a]
        fa = [p for p in pa if p in front]
        ax3.scatter([p['drop_pct'] for p in pa], [p['delay_ms'] for p in pa], [p['saving_pct'] for p in pa], color=GC[a], s=10, alpha=.3)
        ax3.scatter([p['drop_pct'] for p in fa], [p['delay_ms'] for p in fa], [p['saving_pct'] for p in fa], color=GC[a], s=46,
                    edgecolor='black', linewidth=.6, label=f'{lab}: {len(fa)} of {len(pa)} on the 3D frontier')
    ax3.set_xlabel('Packet drop (%)'); ax3.set_ylabel('Delay (ms)'); ax3.set_zlabel('SBS energy saving (%)')
    ax3.view_init(elev=22, azim=-128)
    ax3.set_title(f'3D Pareto frontier: {len(pts)} grid models (validation loads 0.1-1.0); big dots = not dominated on\n'
                  f'saving, drop and delay together; surface = quadratic fit through them (R² = {r2:.2f}), drawn only near them', fontsize=10)
    ax3.legend(loc='upper left', fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / 'graphs' / '24_pareto_3d.png', dpi=150); plt.close(fig)

# ---------- summary ----------
txt = [f'PARALLEL COORDINATES: {len(learn)} distinct trained models from {", ".join(n_runs)}; exact mean reward terms on the synthetic',
       'test (loads 0.1/0.3/0.5/1.0, seed 90000). Not dominated on the five terms together:']
for m in sorted([m for m in learn if m['pareto_5terms']], key=lambda m: -m['E']):
    txt.append(f"  {m['run']:7s} {m['method']:14s} seed {m['seed']:6s} w_L {m['w_loss']:g}: E {m['E']:.3f} R {m['R']:.3f} L {m['L']:.4f} "
               f"D {m['D']:.3f} C {m['C']:.4f}  reward {m['reward_cp2']:.3f}  (saving {m['saving_pct']:.1f}%, drop {m['drop_pct']:.2f}%)")
cnt = defaultdict(lambda: [0, 0])
for m in learn:
    cnt[m['method']][0] += 1; cnt[m['method']][1] += m['pareto_5terms']
txt += ['', 'per method: models / not dominated on the 5 terms'] + [f'  {k:14s} {v[0]:3d} / {v[1]}' for k, v in cnt.items()]
if args.grid_points:
    txt += ['', f'3D FRONTIER (grid models, saving vs drop vs delay): {len(front)} of {len(pts)} not dominated; quadratic fit R² = {r2:.2f}']
    for a in ('ddqn', 'ppo', 'qlearning'):
        txt.append(f"  {a:10s} {sum(p['algo'] == a for p in front)} of {sum(p['algo'] == a for p in pts)}")
(OUT / 'summary_multi.txt').write_text('\n'.join(txt) + '\n'); print('\n'.join(txt))

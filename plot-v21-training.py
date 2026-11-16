"""v21 training graphs and tables in the previous student's layout (supervisor, 10 Nov 2026).

Graphs (x = training episode, v9 look: 25-episode trailing moving average, bold = mean of the 5 seeds, band = lowest
to highest seed, Always ACTIVE = dashed grey on the same episodes):
  01 reward (real units), 02 served SINR with the SINR class lines, 03 SBS energy (% of Always ACTIVE),
  04 SBS energy efficiency (% of Always ACTIVE), 05 packet drop, 06 SBS power, 07 SBS energy efficiency,
  08 reward split (bar chart: the five reward terms + the reward per method, first / middle / last 50 episodes).
Tables: first 50 / middle 50 / last 50 training episodes (training_tables.txt, csv/training_windows.csv).

Per episode the values are network level over the 5 SBSs: reward = mean points per SBS per step; power = mean SBS
power; drop = dropped / (delivered + dropped); SBS EE = delivered bits / SBS energy; served SINR = mean of the
per-step served SINR (dB); reward terms = mean signed points per SBS per step (they add up to the reward).

Usage: python3 plot-v21-training.py --final-dir results/final-v21-sinr-reward_<ts>
                                    --baseline-dir results/training-baseline-v21_<ts> --out results/v21-training-graphs_<ts>"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PACKET_BITS = 1200 * 8
STEP_S = 0.001
LABEL = {'fed-ddqn': 'Federated DDQN', 'fed-ppo': 'Federated PPO', 'fed-qlearning': 'Federated Q-learning',
         'ind-ddqn': 'Independent DDQN', 'always-active': 'Always ACTIVE'}
COLOR = {'fed-ddqn': '#1f77b4', 'fed-ppo': '#2ca02c', 'fed-qlearning': '#9467bd', 'ind-ddqn': '#ff7f0e',
         'always-active': '#333333'}
TERMS = {'r_energy': ('Energy', '#2ca02c'), 'r_throughput': ('Throughput', '#1f77b4'), 'r_loss': ('Packet loss', '#d62728'),
         'r_delay': ('Delay', '#ff7f0e'), 'r_switching': ('Switching', '#8c564b')}
SINR_CLASSES = [(20, 'Excellent'), (13, 'Good'), (0, 'Fair')]  # lower edge of each class; below 0 dB = Poor
WINDOWS = {'first 50 (ep 0-49)': (0, 49), 'middle 50 (ep 275-324)': (275, 324), 'last 50 (ep 550-599)': (550, 599)}
WARMUP = 20  # episodes of forced ACTIVE warm-up (DDQN, Q-learning)
XLABEL = 'Training episode'
# plot-v21-tests.py reuses these functions for the test graphs: it sets XLABEL = 'Test episode', WARMUP = 0 (no
# shaded warm-up) and replaces smooth with the centred test-seed / Milan moving average.

# The v9 moving average and seed band, shared with the earlier training graphs (plot-episode-metrics.py).
_spec = importlib.util.spec_from_file_location('pem', HERE / 'plot-episode-metrics.py')
_pem = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pem)
smooth, WINDOW = _pem.smooth, _pem.WINDOW


# ---- one run -> one row per episode ----
# episodes.csv has one row per SBS per episode; served SINR and the reward terms are only in steps.csv (one row per
# SBS per step). An episode counts only when all 5 SBSs finished all 128 steps.
def per_episode(run_dir):
    e = pd.read_csv(run_dir / 'episodes.csv')
    g = e.groupby('episode')
    out = pd.DataFrame({'sbs_rows': g.size(), 'steps': g['steps'].sum(), 'reward': g['mean_reward'].mean(),
                        'energy_j': g['modeled_energy_j'].sum(), 'delivered': g['delivered_packets'].sum(),
                        'dropped': g['dropped_packets'].sum(), 'active': g['action_active'].sum()})
    out = out[(out['sbs_rows'] == 5) & (out['steps'] == 5 * 128)].copy()
    out['power_w'] = out['energy_j'] / (out['steps'] * STEP_S)
    out['drop_pct'] = 100 * out['dropped'] / (out['delivered'] + out['dropped']).clip(lower=1)
    out['ee_mbit_per_j'] = out['delivered'] * PACKET_BITS / out['energy_j'] / 1e6
    out['active_pct'] = 100 * out['active'] / out['steps']
    s = pd.read_csv(run_dir / 'steps.csv', usecols=['episode', 'served_sinr_db', *TERMS])
    out['served_sinr_db'] = s.dropna(subset=['served_sinr_db']).groupby('episode')['served_sinr_db'].mean()
    for t in TERMS:
        out[t] = s.groupby('episode')[t].mean()
    return out


# ---- the series of one method: one row per seed, one column per episode ----
# pct=True: each seed as % of Always ACTIVE on the same episodes (same seed = same episodes and traffic), taken as
# moving average of the agent / moving average of Always ACTIVE (ratio of means, like the tables), so the rows come
# back ALREADY smoothed. A per-episode ratio would be inflated by noisy episodes (EE swings a lot per episode).
def series(runs, method, key, pct=False):
    rows = []
    for (m, s), df in sorted(runs.items()):
        if m != method:
            continue
        y = df[key]
        if pct:
            base = runs.get(('always-active', s))
            if base is None:
                continue
            y = (y, base[key])
        rows.append(y)
    if not rows:
        return None, None
    n = min(int((r[0] if pct else r).index.max()) + 1 for r in rows)
    x = np.arange(n)
    if pct:
        return x, np.array([100 * smooth(a.reindex(x).to_numpy(float)) / smooth(b.reindex(x).to_numpy(float))
                            for a, b in rows])
    return x, np.array([r.reindex(x).to_numpy(float) for r in rows])


# ---- one training graph ----
# Bold line = moving average of the seed mean; band = lowest to highest moving-averaged seed; dashed = Always ACTIVE.
def figure(runs, key, ylabel, title, fname, out, pct=False, hlines=(), classes=False, ylim=None):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for m in LABEL:
        if pct and m == 'always-active':
            continue
        x, arr = series(runs, m, key, pct)
        if x is None:
            continue
        mean = np.nanmean(arr, axis=0)
        if m == 'always-active':
            ax.plot(x, smooth(mean), lw=2, ls='--', color=COLOR[m], label=LABEL[m], zorder=4)
            continue
        sm = arr if pct else np.array([smooth(r) for r in arr])  # pct rows are already smoothed (see series)
        ax.fill_between(x, np.nanmin(sm, 0), np.nanmax(sm, 0), color=COLOR[m], alpha=.2, lw=0, zorder=1)
        ax.plot(x, mean if pct else smooth(mean), lw=1.8, color=COLOR[m], label=LABEL[m], zorder=3)
    if pct:
        ax.axhline(100, color=COLOR['always-active'], ls='--', lw=2, label='Always ACTIVE')
    for yv, lab in hlines:
        ax.axhline(yv, color='red', ls=':', lw=1.2)
        ax.text(1.0, yv, f' {lab}', color='red', va='center', fontsize=8, transform=ax.get_yaxis_transform())
    if classes:  # SINR classes (supervisor): Excellent >= 20, Good 13-20, Fair 0-13, Poor < 0 dB
        for yv, lab in SINR_CLASSES:
            ax.axhline(yv, color='red', ls=':', lw=1.2)
            ax.text(1.0, yv, f' {lab}', color='red', va='bottom', fontsize=8, transform=ax.get_yaxis_transform())
        ax.text(1.0, 0, ' Poor', color='red', va='top', fontsize=8, transform=ax.get_yaxis_transform())
    if WARMUP:
        ax.axvspan(0, WARMUP, color='#bbbbbb', alpha=.35, lw=0, label='Warm-up')
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8, loc='best')
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)
    return fname


# ---- reward split: bar chart (user, 16 Nov) ----
# One panel per window of episodes (training: first / middle / last 50; tests: all test episodes). In each panel a group
# of bars per reward term and the total reward, one bar per method (same colours as the line graphs). Bar = mean points
# per SBS per step: each seed averaged over the window first, then the seeds (as the tables). Terms add up to the reward.
def reward_split(runs, out, windows=None):
    windows = windows or WINDOWS
    methods = [m for m in LABEL if any(mm == m for mm, _ in runs)]
    keys = [*TERMS, 'reward']
    names = [TERMS[t][0] for t in TERMS] + ['Reward']
    x = np.arange(len(keys))
    width = 0.8 / len(methods)
    fig, axes = plt.subplots(len(windows), 1, figsize=(10, 3.8 * len(windows)), sharey=True, squeeze=False)
    for ax, (wname, (lo, hi)) in zip(axes[:, 0], windows.items()):
        for i, m in enumerate(methods):
            per_seed = [window(df, lo, hi) for (mm, _), df in runs.items() if mm == m]
            per_seed = [v for v in per_seed if v is not None]
            if not per_seed:
                continue
            mean = pd.DataFrame(per_seed).mean()
            ax.bar(x - 0.4 + width * (i + 0.5), [mean[k] for k in keys], width * 0.88, color=COLOR[m], label=LABEL[m], zorder=3)
        ax.axhline(0, color='#555555', lw=.8, zorder=2)
        ax.axvline(len(TERMS) - 0.5, color='#999999', lw=1, ls=':')  # terms on the left, their total on the right
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_title(wname[0].upper() + wname[1:], fontsize=10)
        ax.set_ylabel('Points (per SBS per step)')
        ax.grid(alpha=.3, axis='y', zorder=0)
    # Legend in its own strip under the panels, so it never covers a bar; the title above the first panel.
    height = fig.get_size_inches()[1]
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, ncol=len(methods), loc='lower center', frameon=False)
    fig.suptitle('Reward split', fontsize=11)
    fig.tight_layout(rect=(0, 0.35 / height, 1, 1 - 0.1 / height))
    fig.savefig(out / '08_reward_split.png', dpi=150)
    plt.close(fig)
    return '08_reward_split.png'


# ---- first / middle / last 50 episodes ----
# Each seed is averaged over the window first, then the seeds; % of Always ACTIVE per seed (same episodes).
def window(df, lo, hi):
    w = df.loc[(df.index >= lo) & (df.index <= hi)]
    if len(w) < hi - lo + 1:
        return None
    return w[['reward', 'power_w', 'drop_pct', 'ee_mbit_per_j', 'served_sinr_db', 'active_pct', *TERMS]].mean()


def tables(runs, out):
    rows = []
    for wname, (lo, hi) in WINDOWS.items():
        for m in LABEL:
            per_seed = {s: window(df, lo, hi) for (mm, s), df in runs.items() if mm == m}
            per_seed = {s: v for s, v in per_seed.items() if v is not None}
            if not per_seed:
                continue
            t = pd.DataFrame(per_seed).T
            row = dict(window=wname, method=LABEL[m], seeds=len(t), **t.mean().to_dict(),
                       reward_min=t['reward'].min(), reward_max=t['reward'].max(),
                       drop_min=t['drop_pct'].min(), drop_max=t['drop_pct'].max())
            base = {s: window(runs[('always-active', s)], lo, hi) for s in per_seed if ('always-active', s) in runs}
            base = {s: b for s, b in base.items() if b is not None}
            if base and m != 'always-active':
                row['energy_pct_of_aa'] = np.mean([100 * t.loc[s, 'power_w'] / b['power_w'] for s, b in base.items()])
                row['ee_pct_of_aa'] = np.mean([100 * t.loc[s, 'ee_mbit_per_j'] / b['ee_mbit_per_j'] for s, b in base.items()])
            rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(out / 'csv' / 'training_windows.csv', index=False)

    def f(v, fmt):
        return '-' if v is None or pd.isna(v) else format(v, fmt)

    lines = ['v21 training, mean of 5 seeds per window (reward and drop: min-max over the seeds in brackets).',
             'Reward = real units per SBS per step. Energy / EE % = of Always ACTIVE on the same episodes (100% = same).', '']
    for wname in WINDOWS:
        lines += [f'== {wname}', f"{'method':22s} {'reward':>22s} {'power W':>8s} {'energy %AA':>10s} {'EE Mbit/J':>9s} "
                                 f"{'EE %AA':>7s} {'drop %':>17s} {'SINR dB':>8s} {'ACTIVE %':>8s}"]
        for _, r in tab[tab['window'] == wname].iterrows():
            lines.append(f"{r['method']:22s} {f(r['reward'], '7.1f')} ({f(r['reward_min'], '6.1f')}..{f(r['reward_max'], '6.1f')}) "
                         f"{f(r['power_w'], '8.2f')} {f(r.get('energy_pct_of_aa'), '10.1f')} {f(r['ee_mbit_per_j'], '9.3f')} "
                         f"{f(r.get('ee_pct_of_aa'), '7.1f')} {f(r['drop_pct'], '5.2f')} ({f(r['drop_min'], '4.1f')}..{f(r['drop_max'], '4.1f')}) "
                         f"{f(r['served_sinr_db'], '8.1f')} {f(r['active_pct'], '8.1f')}")
        lines.append('')
    lines.append('Reward split (mean points per SBS per step; terms add up to the reward)')
    for wname in WINDOWS:
        lines += [f'== {wname}', f"{'method':22s} " + ' '.join(f'{TERMS[t][0]:>11s}' for t in TERMS) + f" {'reward':>8s}"]
        for _, r in tab[tab['window'] == wname].iterrows():
            lines.append(f"{r['method']:22s} " + ' '.join(f"{f(r[t], '11.1f')}" for t in TERMS) + f" {f(r['reward'], '8.1f')}")
        lines.append('')
    (out / 'training_tables.txt').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--final-dir', type=Path, required=True)
    ap.add_argument('--baseline-dir', type=Path, required=True, help='Always ACTIVE replay (needs check.txt = complete)')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if not (args.baseline_dir / 'check.txt').exists():
        raise SystemExit(f'{args.baseline_dir} has no check.txt: the Always ACTIVE replay is not complete')
    G = args.out / 'graphs'
    G.mkdir(parents=True, exist_ok=True)
    (args.out / 'csv').mkdir(exist_ok=True)

    # ---- read every run ----
    runs = {}
    for p in sorted(d for d in (args.final_dir / 'training').glob('*-seed*') if d.is_dir()):
        m, s = p.name.rsplit('-seed', 1)
        runs[(m, s)] = per_episode(p)
    for p in sorted(d for d in args.baseline_dir.glob('always-active-seed*') if d.is_dir()):
        runs[('always-active', p.name.rsplit('-seed', 1)[1])] = per_episode(p)
    pd.concat({k: v for k, v in runs.items()}, names=['method', 'seed', 'episode']).to_csv(args.out / 'csv' / 'training_episodes.csv')

    # ---- graphs (short titles, units in brackets) ----
    made = [figure(runs, 'reward', 'Reward (points per SBS per step)', 'Training reward', '01_reward.png', G),
            figure(runs, 'served_sinr_db', 'Served SINR (dB)', 'Served SINR', '02_served_sinr.png', G, classes=True, ylim=(-3, 30)),
            figure(runs, 'power_w', 'SBS energy (% of Always ACTIVE)', 'SBS energy vs Always ACTIVE', '03_energy_pct.png', G, pct=True),
            figure(runs, 'ee_mbit_per_j', 'SBS EE (% of Always ACTIVE)', 'SBS energy efficiency vs Always ACTIVE', '04_ee_pct.png', G, pct=True),
            figure(runs, 'drop_pct', 'Packet drop (%)', 'Packet drop', '05_packet_drop.png', G, hlines=[(5, 'QoS limit 5%')]),
            figure(runs, 'power_w', 'SBS power (W)', 'SBS power', '06_sbs_power.png', G),
            figure(runs, 'ee_mbit_per_j', 'SBS EE (Mbit/J)', 'SBS energy efficiency', '07_ee.png', G),
            reward_split(runs, G)]
    tables(runs, args.out)
    print('written', ', '.join(made))

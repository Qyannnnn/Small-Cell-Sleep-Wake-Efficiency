"""Chapter 4 training graphs (17 Dec 2026): one set per algorithm plus the comparison, for the final report.

Runs (results/final-v22b_20261125-1338):
  Federated / Independent DDQN  training/{fed,ind}-ddqn-seed*
  Federated PPO (+ value norm)  training-ppo-fix/fed-ppo-seed*
  Federated Q-learning (re-tuned) training-q-fix/fed-qlearning-seed*
  Always ACTIVE                 replay/always-active-seed<s>-ep*  (the same training episodes, per seed)
Look as the other report graphs: 25-episode moving average, bold = mean of the 5 seeds, band = lowest..highest seed,
grey = 20-episode ACTIVE warm-up (DDQN, Q-learning), dashed = Always ACTIVE on the same episodes.

Per algorithm X (ddqn, ppo, qlearning):
  X_1_learning.png  reward, reward gain over Always ACTIVE per seed, time in each mode
  X_2_network.png   SBS power (% of Always ACTIVE), SBS EE, served SINR, packet drop
Comparison: cmp_1_convergence.png, ; tables.txt (all numbers in the text).

Usage: .venv/bin/python plot-ch4-training.py --final-dir results/final-v22b_20261125-1338 --out results/<folder>
"""
import argparse
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('tr', HERE / 'plot-v21-training.py')
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)
tr.PACKET_BITS = 1500 * 8
smooth = tr.smooth

M = {  # key: (label, colour, folder, run name)
    'fed-ddqn': ('Federated DDQN', '#1f77b4', 'training', 'fed-ddqn'),
    'ind-ddqn': ('Independent DDQN', '#ff7f0e', 'training', 'ind-ddqn'),
    'fed-ppo': ('Federated PPO', '#2ca02c', 'training-ppo-fix', 'fed-ppo'),
    'fed-qlearning': ('Federated Q-learning', '#9467bd', 'training-q-fix', 'fed-qlearning'),
}
AA = ('Always ACTIVE', '#333333')
MODES = [('active', 'ACTIVE', '#e76f51'), ('sm1', 'SM1', '#f4a261'), ('sm2', 'SM2', '#8ab17d'), ('sm3', 'SM3', '#264653')]
SINR_CLASSES = [(20, 'Excellent'), (13, 'Good'), (0, 'Fair')]
N_EP, WARM, LAST = 1000, 20, 100


def per_episode(run_dir):
    out = tr.per_episode(run_dir)
    e = pd.read_csv(run_dir / 'episodes.csv')
    g = e.groupby('episode')
    for k, _, _ in MODES:
        out[f'{k}_pct'] = 100 * g[f'action_{k}'].sum() / g['steps'].sum()
    out['load'] = g['load'].first()
    return out


def replay(final_dir, seed):
    parts = []
    for d in sorted((final_dir / 'replay').glob(f'always-active-seed{seed}-ep*')):
        if d.is_dir():
            df = tr.per_episode(d)
            df.index = df.index + int(d.name.rsplit('-ep', 1)[1])
            parts.append(df)
    return pd.concat(parts).sort_index()


def arr(runs, key, col):
    x = np.arange(N_EP)
    return x, np.array([df[col].reindex(x).to_numpy(float) for (m, s), df in sorted(runs.items()) if m == key])


def gain(runs, key):
    x = np.arange(N_EP)
    rows = [(df['reward'] - runs[('aa', s)]['reward']).reindex(x).to_numpy(float)
            for (m, s), df in sorted(runs.items()) if m == key]
    return x, np.array(rows)


def pct_of_aa(runs, key, col):
    x = np.arange(N_EP)
    rows = []
    for (m, s), df in sorted(runs.items()):
        if m == key:
            a = df[col].reindex(x).to_numpy(float)
            b = runs[('aa', s)][col].reindex(x).to_numpy(float)
            rows.append(100 * smooth(a) / smooth(b))
    return x, np.array(rows)


def band(ax, x, rows, colour, label, presmoothed=False):
    sm = rows if presmoothed else np.array([smooth(r) for r in rows])
    ax.fill_between(x, np.nanmin(sm, 0), np.nanmax(sm, 0), color=colour, alpha=.2, lw=0)
    ax.plot(x, np.nanmean(sm, 0), color=colour, lw=1.8, label=label)


def deco(ax, title, ylabel, warm=True):
    if warm:  # 20-episode ACTIVE warm-up of DDQN and Q-learning, shaded grey
        ax.axvspan(0, WARM, color='#bbbbbb', alpha=.35, lw=0)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_xlabel('Training episode', fontsize=9)
    ax.grid(alpha=.3)
    ax.tick_params(labelsize=8)


def aa_line(ax, runs, col):
    x, rows = arr(runs, 'aa', col)
    ax.plot(x, smooth(np.nanmean(rows, 0)), color=AA[1], ls='--', lw=1.6, label=AA[0])


def classes(ax):
    for yv, lab in SINR_CLASSES:
        ax.axhline(yv, color='red', ls=':', lw=1)
        ax.text(1.0, yv, f' {lab}', color='red', va='bottom', fontsize=7, transform=ax.get_yaxis_transform())


def panel_reward(ax, runs, keys, baseline=False):
    for k in keys:
        x, rows = arr(runs, k, 'reward')
        band(ax, x, rows, M[k][1], M[k][0])
    if baseline:
        aa_line(ax, runs, 'reward')
    deco(ax, 'Training reward', 'Reward (points per SBS per step)', warm=any(k != 'fed-ppo' for k in keys))
    ax.legend(fontsize=7)


TERM_NAMES = [('r_energy', 'Energy'), ('r_throughput', 'Throughput'), ('r_loss', 'Packet loss'),
              ('r_delay', 'Delay'), ('r_switching', 'Switching')]


def panel_split_bars(ax, runs, k):
    """Reward split of ONE method: five vertical bars in the method colour with their values (last LAST episodes)."""
    vals = [np.mean([runs[(m, s)][c].loc[N_EP - LAST:N_EP - 1].mean() for (m, s) in sorted(runs) if m == k])
            for c, _ in TERM_NAMES]
    x = np.arange(len(vals))
    ax.bar(x, vals, color=M[k][1], width=.6)
    for i, v in enumerate(vals):
        ax.text(i, v + (6 if v >= 0 else -6), f'{v:.1f}', ha='center', va='bottom' if v >= 0 else 'top', fontsize=8)
    ax.axhline(0, color='black', lw=.8)
    ax.set_xticks(x, [n for _, n in TERM_NAMES], fontsize=8)
    ax.set_ylabel('Points per SBS per step', fontsize=9)
    ax.set_title(f'Reward split (last {LAST} episodes, net reward {sum(vals):.1f})', fontsize=10)
    lo, hi = min(vals + [0]), max(vals + [0])
    ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.15 * (hi - lo))
    ax.grid(alpha=.3, axis='y')
    ax.tick_params(labelsize=8)


def panel_split(ax, runs, keys):
    """Reward split in the report format (plot-v21-training.split_panel): one horizontal stacked bar per method,
    gains right of 0, penalties left of 0, diamond = net reward; mean of the seeds over the last LAST episodes."""
    if isinstance(keys, str):
        keys = [keys]
    cols = [c for c, _ in TERM_NAMES] + ['reward']
    means = {k: pd.Series({c: np.mean([runs[(m, s)][c].loc[N_EP - LAST:N_EP - 1].mean()
                                       for (m, s) in sorted(runs) if m == k]) for c in cols}) for k in keys}
    tr.split_panel(ax, means)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi + 0.15 * (hi - lo))
    ax.set_ylim(len(keys) - 0.4, -0.6) if len(keys) > 1 else ax.set_ylim(0.9, -0.9)
    ax.set_title(f'Reward split (last {LAST} episodes)', fontsize=10)
    ax.xaxis.label.set_size(8)
    ax.tick_params(labelsize=8)
    h, l = ax.get_legend_handles_labels()
    u = dict(zip(l, h))
    order = ['Net reward', *[n for n, _ in tr.TERMS.values()]]
    ax.legend([u[o] for o in order if o in u], [o for o in order if o in u], fontsize=7, ncol=3,
              loc='upper center', bbox_to_anchor=(0.5, -0.2), frameon=False)


def panel_gain_seeds(ax, runs, k, tag):
    x, rows = gain(runs, k)
    seeds = sorted(s for (m, s) in runs if m == k)
    for r, s in zip(rows, seeds):
        ax.plot(x, smooth(r), lw=.9, alpha=.75, label=f'seed {s}')
    ax.plot(x, smooth(np.nanmean(rows, 0)), color='black', lw=2, label='mean of 5 seeds')
    ax.axhline(0, color=AA[1], ls='--', lw=1.4)
    ax.text(0.01, 0, ' Always ACTIVE', fontsize=7, va='bottom', transform=ax.get_yaxis_transform())
    deco(ax, f'{tag} Reward gain over Always ACTIVE: {M[k][0]}', 'Gain (points per SBS per step)', warm=k != 'fed-ppo')
    ax.legend(fontsize=6, ncol=2, loc='lower right')


def panel_modes(ax, runs, k, tag):
    x = np.arange(N_EP)
    ys = [smooth(np.nanmean(arr(runs, k, f'{c}_pct')[1], 0)) for c, _, _ in MODES]
    ax.stackplot(x, ys, labels=[l for _, l, _ in MODES], colors=[c for _, _, c in MODES], alpha=.9)
    deco(ax, f'{tag} Time in each mode: {M[k][0]}', 'Share of SBS steps (%)', warm=k != 'fed-ppo')
    ax.set_ylim(0, 100)
    ax.set_xlim(0, N_EP - 1)
    ax.legend(fontsize=7, loc='upper right', ncol=4)


def network_panels(axs, runs, keys):
    warm = any(k != 'fed-ppo' for k in keys)
    ax = axs[0, 0]
    for k in keys:
        x, rows = arr(runs, k, 'power_w')
        band(ax, x, rows, M[k][1], M[k][0])
    aa_line(ax, runs, 'power_w')
    deco(ax, 'SBS power consumption', 'Mean power per SBS (W)', warm)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7)
    ax = axs[0, 1]
    for k in keys:
        x, rows = arr(runs, k, 'ee_mbit_per_j')
        band(ax, x, rows, M[k][1], M[k][0])
    aa_line(ax, runs, 'ee_mbit_per_j')
    deco(ax, 'SBS energy efficiency', 'EE (Mbit/J)', warm)
    ax.legend(fontsize=7)
    ax = axs[1, 0]
    for k in keys:
        x, rows = arr(runs, k, 'served_sinr_db')
        band(ax, x, rows, M[k][1], M[k][0])
    aa_line(ax, runs, 'served_sinr_db')
    classes(ax)
    deco(ax, 'User SINR', 'SINR (dB)', warm)
    ax.legend(fontsize=7, loc='lower right')
    ax = axs[1, 1]
    for k in keys:
        x, rows = arr(runs, k, 'drop_pct')
        band(ax, x, rows, M[k][1], M[k][0])
    aa_line(ax, runs, 'drop_pct')
    deco(ax, 'Packet drop', 'Drop (%)', warm)
    ax.legend(fontsize=7)


def network_figure(runs, keys, fname, out, title):
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5))
    network_panels(axs, runs, keys)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)


def training_figure(runs, k, fname, out, title):
    """All-in-one training figure of one method: reward, reward split, power, EE, SINR, packet drop."""
    fig, axs = plt.subplots(3, 2, figsize=(12, 11))
    panel_reward(axs[0, 0], runs, [k])
    panel_split_bars(axs[0, 1], runs, k)
    network_panels(axs[1:, :], runs, [k])
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)


def learning_figure(runs, keys, fname, out, title):
    if len(keys) == 1:
        k = keys[0]
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
        panel_reward(axs[0], runs, keys)
        panel_split(axs[1], runs, k)
    else:  # DDQN: federated and independent side by side
        fig, axs = plt.subplots(2, 3, figsize=(17, 9))
        panel_reward(axs[0, 0], runs, keys)
        panel_gain_seeds(axs[0, 1], runs, keys[0], '(b)')
        panel_gain_seeds(axs[0, 2], runs, keys[1], '(c)')
        ax = axs[1, 0]
        seeds = sorted({s for (m, s) in runs if m == keys[0]})
        w = .38
        for i, k in enumerate(keys):
            v = [runs[(k, s)]['reward'].loc[N_EP - 50:N_EP - 1].mean() for s in seeds]
            ax.bar(np.arange(len(seeds)) + (i - .5) * w, v, w, color=M[k][1], label=M[k][0])
            for j, y in enumerate(v):
                ax.text(j + (i - .5) * w, y + 3, f'{y:.0f}', ha='center', fontsize=7)
        ax.set_xticks(range(len(seeds)), [f'seed {s}' for s in seeds], fontsize=7)
        ax.set_ylabel('Reward, last 50 episodes', fontsize=9)
        ax.set_title('Final training reward of each seed', fontsize=10)
        ax.set_ylim(0, 470)
        ax.grid(alpha=.3, axis='y')
        ax.legend(fontsize=7, loc='lower right')
        panel_modes(axs[1, 1], runs, keys[0], '(e)')
        panel_modes(axs[1, 2], runs, keys[1], '(f)')
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)


def fed_vs_ind_figure(runs, out, fname='ddqn_3_fed_vs_ind.png'):
    """Objective 2: Federated vs Independent DDQN side by side - reward, final reward per seed, power, packet drop."""
    keys = ['fed-ddqn', 'ind-ddqn']
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5))
    panel_reward(axs[0, 0], runs, keys)
    ax = axs[0, 1]
    seeds = sorted({s for (m, s) in runs if m == keys[0]})
    w = .38
    for i, k in enumerate(keys):
        v = [runs[(k, s)]['reward'].loc[N_EP - LAST:N_EP - 1].mean() for s in seeds]
        ax.bar(np.arange(len(seeds)) + (i - .5) * w, v, w, color=M[k][1], label=M[k][0])
        for j, y in enumerate(v):
            ax.text(j + (i - .5) * w, y + 3, f'{y:.0f}', ha='center', fontsize=7)
    ax.set_xticks(range(len(seeds)), [f'seed {s}' for s in seeds], fontsize=7)
    ax.set_ylabel(f'Reward, last {LAST} episodes', fontsize=9)
    ax.set_title('Final training reward of each seed', fontsize=10)
    ax.set_ylim(0, 470)
    ax.grid(alpha=.3, axis='y')
    ax.legend(fontsize=7, loc='lower right')
    ax = axs[1, 0]
    for k in keys:
        x, rows = arr(runs, k, 'power_w')
        band(ax, x, rows, M[k][1], M[k][0])
    aa_line(ax, runs, 'power_w')
    deco(ax, 'SBS power consumption', 'Mean power per SBS (W)')
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7)
    ax = axs[1, 1]
    for k in keys:
        x, rows = arr(runs, k, 'drop_pct')
        band(ax, x, rows, M[k][1], M[k][0])
    aa_line(ax, runs, 'drop_pct')
    deco(ax, 'Packet drop', 'Drop (%)')
    ax.legend(fontsize=7)
    fig.suptitle('Federated against Independent DDQN in training', fontsize=12)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)


# ---- comparison ----

def convergence_episode(mean_gain):
    """Convergence episode: the first episode after the early dip (lowest point of the 25-episode moving average of
    the seed-mean gain) from which the moving average stays within 10% of the recovery (final - dip) of its final
    value (mean of the last 100 episodes) until the end of training, i.e. 90% of the recovery is reached for good."""
    sm = smooth(mean_gain)
    final = np.nanmean(mean_gain[-LAST:])
    dip_ep = int(np.nanargmin(sm[:N_EP // 2]))
    target = final - 0.1 * (final - sm[dip_ep])
    ok = sm >= target
    for e in range(dip_ep, len(ok)):
        if ok[e:].all():
            return e
    return None


def compare(runs, out):
    keys = list(M)
    lines = []
    # 1 convergence: seed-mean gain + band
    fig, ax = plt.subplots(figsize=(10, 5.2))
    conv = {}
    for k in keys:
        x, rows = arr(runs, k, 'reward')
        band(ax, x, rows, M[k][1], M[k][0])
        conv[k] = convergence_episode(np.nanmean(gain(runs, k)[1], 0))
        if conv[k] is not None:
            ax.axvline(conv[k], color=M[k][1], ls=':', lw=1.4)
    pass  # no Always ACTIVE line on the reward graphs
    deco(ax, 'Training reward of all methods (dotted line: convergence episode)', 'Reward (points per SBS per step)')
    ax.legend(fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(out / 'cmp_1_convergence.png', dpi=150)
    plt.close(fig)

    # all methods in one figure: reward, reward split, power, EE, SINR, packet drop
    fig, axs = plt.subplots(3, 2, figsize=(12, 11))
    ax = axs[0, 0]
    for k in keys:
        x, rows = arr(runs, k, 'reward')
        band(ax, x, rows, M[k][1], M[k][0])
        if conv[k] is not None:
            ax.axvline(conv[k], color=M[k][1], ls=':', lw=1.4)
    deco(ax, 'Training reward (dotted line: convergence episode)', 'Reward (points per SBS per step)')
    ax.legend(fontsize=7, loc='lower right')
    panel_split(axs[0, 1], runs, keys)
    network_panels(axs[1:, :], runs, keys)
    fig.suptitle('Training of all methods', fontsize=13)
    fig.tight_layout()
    fig.savefig(out / 'cmp_all_training.png', dpi=150)
    plt.close(fig)

    # tables
    lines += ['Chapter 4 training numbers (final runs, mean of 5 seeds; lowest..highest seed in brackets).',
              f'Last {LAST} training episodes ({N_EP - LAST}-{N_EP - 1}) unless stated. Training loads U(0.3, 2.0).',
              'EE and drop: mean of the per-episode values (the same averaging as the graph lines and the tests).', '']
    hdr = f"{'method':22s} {'reward':>18s} {'gain over AA':>18s} {'power % AA':>8s} {'EE Mbit/J':>9s} " \
          f"{'SINR dB':>7s} {'drop %':>6s} {'ACTIVE%':>7s} {'SM1%':>5s} {'SM2%':>5s} {'SM3%':>5s} {'conv ep':>7s}"
    lines.append(hdr)

    def last(k, col):
        v = [runs[(m, s)][col].loc[N_EP - LAST:N_EP - 1].mean() for (m, s) in sorted(runs) if m == k]
        return np.mean(v), min(v), max(v)

    def ratio(k, col):  # ratio of sums over the last episodes, like the tables
        v = []
        for (m, s) in sorted(runs):
            if m == k:
                a = runs[(m, s)].loc[N_EP - LAST:N_EP - 1]
                b = runs[('aa', s)].loc[N_EP - LAST:N_EP - 1]
                v.append(100 * a[col].mean() / b[col].mean())
        return np.mean(v)

    def ee(k):
        v = []
        for (m, s) in sorted(runs):
            if m == k:
                a = runs[(m, s)].loc[N_EP - LAST:N_EP - 1]
                v.append(a['ee_mbit_per_j'].mean())   # mean of the episodes, as the graphs and the test results
        return np.mean(v)

    def drop(k):
        v = []
        for (m, s) in sorted(runs):
            if m == k:
                a = runs[(m, s)].loc[N_EP - LAST:N_EP - 1]
                v.append(a['drop_pct'].mean())        # mean of the episodes, as the graphs and the test results
        return np.mean(v)

    for k in keys + ['aa']:
        r = last(k, 'reward')
        if k == 'aa':
            g = (0, 0, 0)
            p, c = 100.0, '-'
        else:
            x, rows = gain(runs, k)
            gs = np.nanmean(rows[:, -LAST:], 1)
            g = (gs.mean(), gs.min(), gs.max())
            p, c = ratio(k, 'power_w'), conv[k]
        md = [last(k, f'{m}_pct')[0] if k != 'aa' else (100 if m == 'active' else 0) for m, _, _ in MODES]
        name = M[k][0] if k != 'aa' else AA[0]
        lines.append(f"{name:22s} {r[0]:6.1f} ({r[1]:3.0f}..{r[2]:3.0f}) {g[0]:6.1f} ({g[1]:4.0f}..{g[2]:4.0f}) "
                     f"{p:8.1f} {ee(k):9.3f} {last(k, 'served_sinr_db')[0]:7.1f} {drop(k):6.1f} "
                     f"{md[0]:7.1f} {md[1]:5.1f} {md[2]:5.1f} {md[3]:5.1f} {str(c):>7s}")

    lines += ['', 'Stability over the last 100 episodes: spread between seeds (highest - lowest seed mean gain) and the',
              'episode-to-episode variation of the seed-mean gain (std of the 25-episode moving average).',
              f"{'method':22s} {'seed spread':>11s} {'wobble (std)':>12s} {'slope /100 ep':>13s}"]
    for k in keys:
        x, rows = gain(runs, k)
        gs = np.nanmean(rows[:, -LAST:], 1)
        mg = np.nanmean(rows, 0)
        sm = smooth(mg)[-LAST:]
        idx = np.arange(N_EP - LAST, N_EP)
        ok = ~np.isnan(mg[-LAST:])
        slope = 100 * np.polyfit(idx[ok], mg[-LAST:][ok], 1)[0]
        lines.append(f"{M[k][0]:22s} {gs.max() - gs.min():11.1f} {np.nanstd(sm):12.1f} {slope:+13.1f}")

    lines += ['', 'Training at light load (episodes 500-999 with load <= 0.5, the closest to the load-0.3 test), mean of 5 seeds:',
              f"{'method':22s} {'episodes':>8s} {'reward':>7s} {'power % AA':>10s} {'EE Mbit/J':>9s} {'drop %':>6s}"]
    for k in keys + ['aa']:
        rr, pp, ee_, dd, n = [], [], [], [], 0
        for (m, s) in sorted(runs):
            if m != k:
                continue
            a = runs[(m, s)].loc[500:N_EP - 1]
            ld = runs[(list(M)[0], s)]['load'].loc[500:N_EP - 1]
            sel = ld[ld <= 0.5].index.intersection(a.index)
            a = a.loc[sel]
            b = runs[('aa', s)].reindex(sel)
            n += len(sel)
            rr.append(a['reward'].mean())
            pp.append(100 * a['power_w'].mean() / b['power_w'].mean())
            ee_.append(a['ee_mbit_per_j'].mean())
            dd.append(a['drop_pct'].mean())
        name = M[k][0] if k != 'aa' else AA[0]
        lines.append(f"{name:22s} {n:8d} {np.mean(rr):7.1f} {np.mean(pp):10.1f} {np.mean(ee_):9.3f} {np.mean(dd):6.1f}")
    (out / 'tables.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--final-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for k, (_, _, folder, name) in M.items():
        for p in sorted(d for d in (a.final_dir / folder).glob(f'{name}-seed*') if d.is_dir()):
            s = p.name.rsplit('-seed', 1)[1]
            runs[(k, s)] = per_episode(p)
            print('read', folder, p.name, flush=True)
    for s in sorted({s for (_, s) in runs}):
        runs[('aa', s)] = replay(a.final_dir, s)
        runs[('aa', s)]['load'] = runs[('fed-ddqn', s)]['load']
    training_figure(runs, 'fed-ddqn', 'ddqn_fed_training.png', a.out, 'Federated DDQN training')
    training_figure(runs, 'ind-ddqn', 'ddqn_ind_training.png', a.out, 'Independent DDQN training')
    fed_vs_ind_figure(runs, a.out)
    training_figure(runs, 'fed-ppo', 'ppo_training.png', a.out, 'Federated PPO training')
    training_figure(runs, 'fed-qlearning', 'qlearning_training.png', a.out, 'Federated Q-learning training')
    compare(runs, a.out)

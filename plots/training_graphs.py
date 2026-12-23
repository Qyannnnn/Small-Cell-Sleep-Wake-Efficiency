"""Training graphs and numbers of Chapter 4 (Section 4.2.1: Figures 4.1-4.6 and Table 4.1).

Input : final-results/data/training_episodes.csv (one row per training episode of every final run, and of Always
        ACTIVE replayed on the same episodes; made by collect_results.py).
Output: ddqn_fed_training.png, ddqn_ind_training.png, ddqn_3_fed_vs_ind.png, ppo_training.png,
        qlearning_training.png, cmp_1_convergence.png, cmp_all_training.png and tables.txt.
Every line is a 25-episode moving average; bold = mean of the 5 seeds, band = lowest to highest seed,
grey = 20-episode ACTIVE warm-up (DDQN, Q-learning), dashed = Always ACTIVE on the same episodes.

Usage: .venv/bin/python plots/training_graphs.py [--data final-results/data] [--out final-results/graphs/training]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


# =====================================================================================================================
# 1. Settings: methods, colours, reward terms
# =====================================================================================================================

M = {  # method: (label, colour)
    'fed-ddqn': ('Federated DDQN', '#1f77b4'),
    'ind-ddqn': ('Independent DDQN', '#ff7f0e'),
    'fed-ppo': ('Federated PPO', '#2ca02c'),
    'fed-qlearning': ('Federated Q-learning', '#9467bd'),
}
AA = ('Always ACTIVE', '#333333')
MODES = [('active', 'ACTIVE', '#e76f51'), ('sm1', 'SM1', '#f4a261'), ('sm2', 'SM2', '#8ab17d'), ('sm3', 'SM3', '#264653')]
TERMS = {'r_energy': ('Energy (E)', '#2a9d8f'), 'r_throughput': ('Throughput (R)', '#8ab17d'),
         'r_loss': ('Packet loss (L)', '#e76f51'), 'r_delay': ('Delay (D)', '#f4a261'),
         'r_switching': ('Switching (C)', '#9b8ec4')}
TERM_NAMES = [('r_energy', 'Energy'), ('r_throughput', 'Throughput'), ('r_loss', 'Packet loss'),
              ('r_delay', 'Delay'), ('r_switching', 'Switching')]
SINR_CLASSES = [(20, 'Excellent'), (13, 'Good'), (0, 'Fair')]   # lower edge of each class
N_EP, WARM, LAST, WINDOW = 1000, 20, 100, 25                    # episodes, warm-up, "last 100", moving average


# =====================================================================================================================
# 2. Data: one table per run, and the moving average
# =====================================================================================================================

def read_runs(data_dir):
    """{(method, seed): one row per episode}; Always ACTIVE is stored under the method 'aa'."""
    df = pd.read_csv(data_dir / 'training_episodes.csv')
    runs = {}
    for (method, seed), part in df.groupby(['method', 'seed']):
        key = 'aa' if method == 'always-active' else method
        runs[(key, str(seed))] = part.set_index('episode').sort_index()
    return runs


def smooth(y, window=WINDOW):
    """Moving average over the last `window` episodes (missing episodes are skipped)."""
    y = np.asarray(y, float)
    ok = ~np.isnan(y)
    cs = np.concatenate([[0.0], np.cumsum(np.where(ok, y, 0.0))])
    cn = np.concatenate([[0], np.cumsum(ok)])
    i = np.arange(len(y))
    lo, hi = np.maximum(0, i - window + 1), i + 1
    n = cn[hi] - cn[lo]
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(n > 0, (cs[hi] - cs[lo]) / n, np.nan)


def arr(runs, key, col):
    """x = episodes, rows = one series per seed."""
    x = np.arange(N_EP)
    return x, np.array([df[col].reindex(x).to_numpy(float) for (m, s), df in sorted(runs.items()) if m == key])


def gain(runs, key):
    """Reward minus the reward of Always ACTIVE on the same episode, one row per seed."""
    x = np.arange(N_EP)
    rows = [(df['reward'] - runs[('aa', s)]['reward']).reindex(x).to_numpy(float)
            for (m, s), df in sorted(runs.items()) if m == key]
    return x, np.array(rows)


# =====================================================================================================================
# 3. Drawing helpers: band, axes, Always ACTIVE line, SINR classes
# =====================================================================================================================

def band(ax, x, rows, colour, label):
    sm = np.array([smooth(r) for r in rows])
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


# =====================================================================================================================
# 4. Panels: reward, reward split, network (power, EE, SINR, drop)
# =====================================================================================================================

def panel_reward(ax, runs, keys):
    for k in keys:
        x, rows = arr(runs, k, 'reward')
        band(ax, x, rows, M[k][1], M[k][0])
    deco(ax, 'Training reward', 'Reward (points per SBS per step)', warm=any(k != 'fed-ppo' for k in keys))
    ax.legend(fontsize=7)


def panel_split_bars(ax, runs, k):
    """Reward split of one method: five bars with their values (last LAST episodes)."""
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


def split_stack(ax, means):
    """One horizontal stacked bar per method: gains right of 0, penalties left of 0, diamond = net reward."""
    methods = list(means)
    for i, m in enumerate(methods):
        right = left = 0.0
        for t, (name, col) in TERMS.items():
            v = means[m][t]
            start = right if v >= 0 else left   # each term continues the stack on its own side of 0
            ax.barh(i, v, left=start, height=0.6, color=col, edgecolor='white', lw=0.8, zorder=3, label=name)
            right, left = (right + v, left) if v >= 0 else (right, left + v)
        net = means[m]['reward']
        ax.plot(net, i, 'D', color='black', ms=8, zorder=5, label='Net reward')
        label = f'net {net:.0f}' if abs(net) >= 10 else f'net {net:.2f}'
        ax.annotate(label, (max(right, net), i), xytext=(5, 0), textcoords='offset points', va='center', fontsize=9)
    ax.axvline(0, color='#333333', lw=.9, zorder=4)
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels([M[m][0] for m in methods])
    ax.invert_yaxis()   # first method on top
    ax.grid(alpha=.3, axis='x', zorder=0)
    ax.set_xlabel('Weighted contribution to the reward (points per SBS per step)')


def panel_split(ax, runs, keys):
    """Reward split of several methods, mean of the seeds over the last LAST episodes."""
    cols = [c for c, _ in TERM_NAMES] + ['reward']
    means = {k: pd.Series({c: np.mean([runs[(m, s)][c].loc[N_EP - LAST:N_EP - 1].mean()
                                       for (m, s) in sorted(runs) if m == k]) for c in cols}) for k in keys}
    split_stack(ax, means)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi + 0.15 * (hi - lo))
    ax.set_ylim(len(keys) - 0.4, -0.6) if len(keys) > 1 else ax.set_ylim(0.9, -0.9)
    ax.set_title(f'Reward split (last {LAST} episodes)', fontsize=10)
    ax.xaxis.label.set_size(8)
    ax.tick_params(labelsize=8)
    h, l = ax.get_legend_handles_labels()
    u = dict(zip(l, h))
    order = ['Net reward', *[n for n, _ in TERMS.values()]]
    ax.legend([u[o] for o in order if o in u], [o for o in order if o in u], fontsize=7, ncol=3,
              loc='upper center', bbox_to_anchor=(0.5, -0.2), frameon=False)


def network_panels(axs, runs, keys):
    """2 x 2 panels: SBS power, SBS energy efficiency, user SINR, packet drop."""
    warm = any(k != 'fed-ppo' for k in keys)
    for ax, col, title, ylabel in [(axs[0, 0], 'power_w', 'SBS power consumption', 'Mean power per SBS (W)'),
                                   (axs[0, 1], 'ee_mbit_per_j', 'SBS energy efficiency', 'EE (Mbit/J)'),
                                   (axs[1, 0], 'served_sinr_db', 'User SINR', 'SINR (dB)'),
                                   (axs[1, 1], 'drop_pct', 'Packet drop', 'Drop (%)')]:
        for k in keys:
            x, rows = arr(runs, k, col)
            band(ax, x, rows, M[k][1], M[k][0])
        aa_line(ax, runs, col)
        if col == 'served_sinr_db':
            classes(ax)
        deco(ax, title, ylabel, warm)
        if col == 'power_w':
            ax.set_ylim(bottom=0)
        ax.legend(fontsize=7, loc='lower right' if col == 'served_sinr_db' else 'best')


# =====================================================================================================================
# 5. Figures of one method (Figures 4.1-4.4) and Federated vs Independent DDQN (Figure 4.3)
# =====================================================================================================================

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


def fed_vs_ind_figure(runs, out, fname='ddqn_3_fed_vs_ind.png'):
    """Federated vs Independent DDQN: reward, final reward of each seed, power, packet drop."""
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
    for ax, col, title, ylabel in [(axs[1, 0], 'power_w', 'SBS power consumption', 'Mean power per SBS (W)'),
                                   (axs[1, 1], 'drop_pct', 'Packet drop', 'Drop (%)')]:
        for k in keys:
            x, rows = arr(runs, k, col)
            band(ax, x, rows, M[k][1], M[k][0])
        aa_line(ax, runs, col)
        deco(ax, title, ylabel)
        if col == 'power_w':
            ax.set_ylim(bottom=0)
        ax.legend(fontsize=7)
    fig.suptitle('Federated against Independent DDQN in training', fontsize=12)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)


# =====================================================================================================================
# 6. Comparison of all methods (Figures 4.5-4.6), convergence episode and Table 4.1 (tables.txt)
# =====================================================================================================================

def convergence_episode(mean_gain):
    """The first episode after the early dip (lowest point of the moving average of the seed-mean gain) from which
    the moving average stays within 10% of the recovery (final - dip) of its final value (mean of the last 100
    episodes) until the end of training, i.e. 90% of the recovery is reached for good."""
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
    conv = {k: convergence_episode(np.nanmean(gain(runs, k)[1], 0)) for k in keys}

    # ---- Figure: training reward of all methods with the convergence episodes ----
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for k in keys:
        x, rows = arr(runs, k, 'reward')
        band(ax, x, rows, M[k][1], M[k][0])
        if conv[k] is not None:
            ax.axvline(conv[k], color=M[k][1], ls=':', lw=1.4)
    deco(ax, 'Training reward of all methods (dotted line: convergence episode)', 'Reward (points per SBS per step)')
    ax.legend(fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(out / 'cmp_1_convergence.png', dpi=150)
    plt.close(fig)

    # ---- Figure: all methods in one figure (reward, reward split, power, EE, SINR, packet drop) ----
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

    # ---- Table 4.1: last 100 training episodes ----
    def last(k, col):
        v = [runs[(m, s)][col].loc[N_EP - LAST:N_EP - 1].mean() for (m, s) in sorted(runs) if m == k]
        return np.mean(v), min(v), max(v)

    def power_pct(k):   # power as % of Always ACTIVE on the same episodes, per seed
        v = []
        for (m, s) in sorted(runs):
            if m == k:
                a = runs[(m, s)].loc[N_EP - LAST:N_EP - 1]
                b = runs[('aa', s)].loc[N_EP - LAST:N_EP - 1]
                v.append(100 * a['power_w'].mean() / b['power_w'].mean())
        return np.mean(v)

    lines = ['Chapter 4 training numbers (final runs, mean of 5 seeds; lowest..highest seed in brackets).',
             f'Last {LAST} training episodes ({N_EP - LAST}-{N_EP - 1}) unless stated. Training loads U(0.3, 2.0).',
             'EE and drop: mean of the per-episode values (the same averaging as the graph lines and the tests).', '',
             f"{'method':22s} {'reward':>18s} {'gain over AA':>18s} {'power % AA':>8s} {'EE Mbit/J':>9s} "
             f"{'SINR dB':>7s} {'drop %':>6s} {'ACTIVE%':>7s} {'SM1%':>5s} {'SM2%':>5s} {'SM3%':>5s} {'conv ep':>7s}"]
    for k in keys + ['aa']:
        r = last(k, 'reward')
        if k == 'aa':
            g, p, c = (0, 0, 0), 100.0, '-'
        else:
            gs = np.nanmean(gain(runs, k)[1][:, -LAST:], 1)
            g, p, c = (gs.mean(), gs.min(), gs.max()), power_pct(k), conv[k]
        md = [last(k, f'{m}_pct')[0] if k != 'aa' else (100 if m == 'active' else 0) for m, _, _ in MODES]
        name = M[k][0] if k != 'aa' else AA[0]
        lines.append(f"{name:22s} {r[0]:6.1f} ({r[1]:3.0f}..{r[2]:3.0f}) {g[0]:6.1f} ({g[1]:4.0f}..{g[2]:4.0f}) "
                     f"{p:8.1f} {last(k, 'ee_mbit_per_j')[0]:9.3f} {last(k, 'served_sinr_db')[0]:7.1f} "
                     f"{last(k, 'drop_pct')[0]:6.1f} {md[0]:7.1f} {md[1]:5.1f} {md[2]:5.1f} {md[3]:5.1f} {str(c):>7s}")

    # ---- stability over the last 100 episodes ----
    lines += ['', 'Stability over the last 100 episodes: spread between seeds (highest - lowest seed mean gain) and the',
              'episode-to-episode variation of the seed-mean gain (std of the 25-episode moving average).',
              f"{'method':22s} {'seed spread':>11s} {'wobble (std)':>12s} {'slope /100 ep':>13s}"]
    for k in keys:
        rows = gain(runs, k)[1]
        gs = np.nanmean(rows[:, -LAST:], 1)
        mg = np.nanmean(rows, 0)
        sm = smooth(mg)[-LAST:]
        idx = np.arange(N_EP - LAST, N_EP)
        ok = ~np.isnan(mg[-LAST:])
        slope = 100 * np.polyfit(idx[ok], mg[-LAST:][ok], 1)[0]
        lines.append(f"{M[k][0]:22s} {gs.max() - gs.min():11.1f} {np.nanstd(sm):12.1f} {slope:+13.1f}")

    # ---- training at light load (closest to the load-0.3 test) ----
    lines += ['', 'Training at light load (episodes 500-999 with load <= 0.5, the closest to the load-0.3 test), mean of 5 seeds:',
              f"{'method':22s} {'episodes':>8s} {'reward':>7s} {'power % AA':>10s} {'EE Mbit/J':>9s} {'drop %':>6s}"]
    for k in keys + ['aa']:
        rr, pp, ee_, dd, n = [], [], [], [], 0
        for (m, s) in sorted(runs):
            if m != k:
                continue
            a = runs[(m, s)].loc[500:N_EP - 1]
            ld = runs[('fed-ddqn', s)]['load'].loc[500:N_EP - 1]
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


# =====================================================================================================================
# 7. Main
# =====================================================================================================================

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, default=ROOT / 'final-results' / 'data')
    ap.add_argument('--out', type=Path, default=ROOT / 'final-results' / 'graphs' / 'training')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    runs = read_runs(a.data)
    training_figure(runs, 'fed-ddqn', 'ddqn_fed_training.png', a.out, 'Federated DDQN training')
    training_figure(runs, 'ind-ddqn', 'ddqn_ind_training.png', a.out, 'Independent DDQN training')
    fed_vs_ind_figure(runs, a.out)
    training_figure(runs, 'fed-ppo', 'ppo_training.png', a.out, 'Federated PPO training')
    training_figure(runs, 'fed-qlearning', 'qlearning_training.png', a.out, 'Federated Q-learning training')
    compare(runs, a.out)

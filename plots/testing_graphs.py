"""Test graphs and numbers of Chapter 4 (Section 4.2.2: Figures 4.7-4.11 and Tables 4.2-4.4).

Input : final-results/data/test_episodes_load0.3.csv (one row per test episode of every final model and of Always
        ACTIVE: 150 unseen test seeds, simulator seed 91000 + k, at load 0.3; made by collect_results.py).
Output: 01_reward, 02_reward_split, 03_power_pct, 04_ee (Mbit/J), 05_sinr (per-user downlink SINR with the SINR
        classes), 06_packet_drop, 07_reward_gain (.png) and test_stats.txt.
x = test seed; bold line = mean of the 5 trained models; band = lowest to highest model; every line is a centred
25-seed moving average; Always ACTIVE dashed.

Usage: .venv/bin/python plots/testing_graphs.py [--data final-results/data] [--out final-results/graphs/testing]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


# =====================================================================================================================
# 1. Settings: methods, colours, reward terms
# =====================================================================================================================

METHODS = ['fed-ppo', 'fed-ddqn', 'fed-qlearning', 'always-active']
LABEL = {'fed-ppo': 'Federated PPO', 'fed-ddqn': 'Federated DDQN', 'fed-qlearning': 'Federated Q-learning',
         'always-active': 'Always ACTIVE'}
COLOR = {'fed-ppo': '#2ca02c', 'fed-ddqn': '#1f77b4', 'fed-qlearning': '#9467bd', 'always-active': '#333333'}
TERMS = {'r_energy': ('Energy (E)', '#2a9d8f'), 'r_throughput': ('Throughput (R)', '#8ab17d'),
         'r_loss': ('Packet loss (L)', '#e76f51'), 'r_delay': ('Delay (D)', '#f4a261'),
         'r_switching': ('Switching (C)', '#9b8ec4')}
SINR_CLASSES = [(20, 'Excellent'), (13, 'Good'), (0, 'Fair')]   # lower edge of each class
PACKET_BITS = 1500 * 8
WINDOW = 25                                                     # test seeds in the moving average


# =====================================================================================================================
# 2. Data: one table per tested model, and the moving average
# =====================================================================================================================

def read_tests(data_dir):
    """{(method, seed): one row per test seed}. Always ACTIVE has no training seed: it is listed under every seed."""
    df = pd.read_csv(data_dir / 'test_episodes_load0.3.csv')
    t = {}
    for (method, seed), part in df[df['method'] != 'always-active'].groupby(['method', 'seed']):
        t[(method, str(int(seed)))] = part.set_index('test_seed_index').sort_index()
    aa = df[df['method'] == 'always-active'].set_index('test_seed_index').sort_index()
    for seed in sorted({s for _, s in t}):
        t[('always-active', seed)] = aa.copy()
    return t


def smooth(y, window=WINDOW):
    """Centred moving average over `window` test seeds (missing values are skipped)."""
    y = np.asarray(y, float)
    ok = ~np.isnan(y)
    cs = np.concatenate([[0.0], np.cumsum(np.where(ok, y, 0.0))])
    cn = np.concatenate([[0], np.cumsum(ok)])
    i = np.arange(len(y))
    lo, hi = np.maximum(0, i - window // 2), np.minimum(len(y), i + window - window // 2)
    n = cn[hi] - cn[lo]
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(n > 0, (cs[hi] - cs[lo]) / n, np.nan)


# =====================================================================================================================
# 3. Line graphs with the band of the 5 models (Figures 4.7, 4.9, 4.10, 4.11 and the packet drop)
# =====================================================================================================================

def band_figures(t, out):
    n = min(int(df.index.max()) + 1 for df in t.values())
    x = np.arange(n)

    def models(m, col):
        return [df[col].reindex(x).to_numpy(float) for (mm, _), df in sorted(t.items()) if mm == m]

    def series(m, key):
        if key == 'ee_mbit_per_j':   # delivered bits / SBS energy, per test seed
            return [d * PACKET_BITS / e / 1e6 for d, e in zip(models(m, 'delivered'), models(m, 'energy_j'))]
        return models(m, key)

    aa_power = np.nanmean(models('always-active', 'power_w'), 0)

    def draw(key, ylabel, title, fname, pct=False, classes=False, ylim=None, ystep=None):
        fig, ax = plt.subplots(figsize=(10, 5.2))
        for m in METHODS:
            if m == 'always-active':
                if pct:
                    ax.axhline(100, color=COLOR[m], ls='--', lw=2, label=LABEL[m])
                else:
                    ax.plot(x, smooth(np.nanmean(series(m, key), 0)), color=COLOR[m], ls='--', lw=2,
                            label=LABEL[m], zorder=4)
                continue
            ys = series(m, key)
            if pct:
                ys = [100 * y / aa_power for y in ys]
            sm = np.array([smooth(y) for y in ys])
            ax.fill_between(x, sm.min(0), sm.max(0), color=COLOR[m], alpha=.2, lw=0)
            ax.plot(x, smooth(np.nanmean(ys, 0)), color=COLOR[m], lw=2, label=LABEL[m], zorder=3)
        if classes:
            for yv, lab in SINR_CLASSES:
                ax.axhline(yv, color='red', ls=':', lw=1)
                ax.text(1.0, yv, f' {lab}', color='red', va='bottom', fontsize=8, transform=ax.get_yaxis_transform())
        if ylim:
            ax.set_ylim(*ylim)
        if ystep:
            ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(ystep))
        ax.set_xlabel('Test seed')
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8, loc='best')
        fig.tight_layout()
        fig.savefig(out / fname, dpi=150)
        plt.close(fig)

    draw('reward', 'Reward (points per SBS per step)', 'Test reward', '01_reward.png', ylim=(-300, 500), ystep=100)
    draw('power_w', 'SBS power consumption (% of Always ACTIVE)', 'SBS power vs Always ACTIVE', '03_power_pct.png',
         pct=True)
    draw('ee_mbit_per_j', 'SBS EE (Mbit/J)', 'SBS energy efficiency', '04_ee.png', ystep=0.2)
    draw('user_sinr_db', 'User SINR (dB)', 'User downlink SINR', '05_sinr.png', classes=True, ylim=(-3, 30))
    draw('drop_pct', 'Packet drop (%)', 'Packet drop', '06_packet_drop.png')


# =====================================================================================================================
# 4. Reward split (Figure 4.8): gains right of 0, penalties left of 0, diamond = net reward
# =====================================================================================================================

def reward_split(t, out, fname='02_reward_split.png'):
    means = {}
    for m in METHODS:   # each model averaged over the 150 test seeds first, then the models
        per_model = [df[[*TERMS, 'reward']].mean() for (mm, _), df in t.items() if mm == m]
        means[m] = pd.DataFrame(per_model).mean()
    fig, axes = plt.subplots(1, 1, figsize=(10, 0.75 * len(means) + 3.0), sharex=True, squeeze=False)
    ax = axes[0, 0]
    for i, m in enumerate(means):
        right = left = 0.0
        for term, (name, col) in TERMS.items():
            v = means[m][term]
            start = right if v >= 0 else left   # each term continues the stack on its own side of 0
            ax.barh(i, v, left=start, height=0.6, color=col, edgecolor='white', lw=0.8, zorder=3, label=name)
            right, left = (right + v, left) if v >= 0 else (right, left + v)
        net = means[m]['reward']
        ax.plot(net, i, 'D', color='black', ms=8, zorder=5, label='Net reward')
        label = f'net {net:.0f}' if abs(net) >= 10 else f'net {net:.2f}'
        ax.annotate(label, (max(right, net), i), xytext=(5, 0), textcoords='offset points', va='center', fontsize=9)
    ax.axvline(0, color='#333333', lw=.9, zorder=4)
    ax.set_yticks(np.arange(len(means)))
    ax.set_yticklabels([LABEL[m] for m in means])
    ax.invert_yaxis()   # first method on top
    ax.grid(alpha=.3, axis='x', zorder=0)
    ax.set_xlabel('Weighted contribution to the reward (points per SBS per step)')
    ax.set_title('All test seeds (load 0.3 only)', fontsize=11)
    lo_x, hi_x = ax.get_xlim()
    ax.set_xlim(lo_x, hi_x + 0.12 * (hi_x - lo_x))   # room for the "net" labels
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    order = ['Net reward', *[n for n, _ in TERMS.values()]]
    height = fig.get_size_inches()[1]
    fig.legend([uniq[k] for k in order if k in uniq], [k for k in order if k in uniq], fontsize=9, ncol=3,
               loc='lower center', frameon=False)
    fig.suptitle('Reward split: gains (right of 0) minus penalties (left of 0); mean of the seeds', fontsize=12)
    fig.tight_layout(rect=(0, 0.7 / height, 1, 1))
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)


# =====================================================================================================================
# 5. Reward gain over Always ACTIVE on each test seed
# =====================================================================================================================

def reward_gain(t, out, fname='07_reward_gain.png'):
    n = min(int(df.index.max()) + 1 for df in t.values())
    x = np.arange(n)

    def mean_of(m):
        return np.nanmean([df['reward'].reindex(x).to_numpy(float) for (mm, _), df in sorted(t.items()) if mm == m], 0)

    aa = mean_of('always-active')
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for m in METHODS[:-1]:
        y = mean_of(m) - aa
        ax.plot(x, y, lw=0.8, alpha=0.3, color=COLOR[m], zorder=2)        # faint: per test seed
        ax.plot(x, smooth(y), lw=2, color=COLOR[m], label=LABEL[m], zorder=3)
    ax.axhline(0, color=COLOR['always-active'], ls='--', lw=2, label='Always ACTIVE (0 = no gain)')
    ax.set_xlabel('Test seed')
    ax.set_ylabel('Reward gain over Always ACTIVE (points per SBS per step)')
    ax.set_title('Reward gain over Always ACTIVE', fontsize=11)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8, loc='best')
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)


# =====================================================================================================================
# 6. Numbers of Tables 4.2-4.4 (test_stats.txt)
# =====================================================================================================================

def test_stats(t, out):
    aa = [v for (m, _), v in t.items() if m == 'always-active'][0]
    lines = ['Test at load 0.3, 150 unseen seeds. Per test seed: mean of the 5 trained models.', '',
             f"{'method':16s} {'reward mean':>11s} {'std over seeds':>14s} {'seeds > AA':>10s} {'min seed':>8s} "
             f"{'max seed':>8s} {'seeds drop>5%':>13s} {'model reward range':>18s}"]
    for m in METHODS:
        dfs = [v for (k, _), v in t.items() if k == m]
        r = pd.concat([d['reward'] for d in dfs], axis=1).mean(axis=1)
        dseed = (pd.concat([d['dropped'] for d in dfs], axis=1).sum(axis=1)
                 / pd.concat([d['delivered'] + d['dropped'] for d in dfs], axis=1).sum(axis=1) * 100)
        per_model = [d['reward'].mean() for d in dfs]
        above = (r > aa['reward']).sum() if m != 'always-active' else 0
        lines.append(f"{m:16s} {r.mean():11.1f} {r.std():14.1f} {above:10d} {r.min():8.1f} {r.max():8.1f} "
                     f"{(dseed > 5).sum():13d} {min(per_model):8.1f}..{max(per_model):6.1f}")
    lines += ['', 'Per method (mean of the 5 models over the 150 seeds): power (W and % of Always ACTIVE), energy '
              'saving %, EE Mbit/J, drop %, active %, model range of the energy saving']
    aa_w = aa['power_w'].mean()
    for m in METHODS:
        dfs = [v for (k, _), v in t.items() if k == m]
        w = [d['power_w'].mean() for d in dfs]
        save = [100 - 100 * x / aa_w for x in w]
        lines.append(f"{m:16s} {np.mean(w):6.2f} W {100 * np.mean(w) / aa_w:6.1f}%  saving {np.mean(save):5.1f}%  "
                     f"EE {np.mean([d['ee_mbit_per_j'].mean() for d in dfs]):.3f}  "
                     f"drop {np.mean([d['drop_pct'].mean() for d in dfs]):.2f}%  "
                     f"active {np.mean([d['active_pct'].mean() for d in dfs]):5.1f}%  "
                     f"saving range {min(save):.1f}-{max(save):.1f}")
    lines += ['', 'User SINR (dB) over all users and seeds: mean of per-seed values / median of per-seed values']
    for m in METHODS:
        dfs = [v for (k, _), v in t.items() if k == m]
        u = pd.concat([d['user_sinr_db'] for d in dfs], axis=1).mean(axis=1)
        lines.append(f"{m:16s} mean {u.mean():5.1f}  median {u.median():5.1f}")
    lines += ['', 'Reward split (points per SBS per step), mean of models and seeds:']
    for m in METHODS:
        dfs = [v for (k, _), v in t.items() if k == m]
        c = {x: np.mean([d[x].mean() for d in dfs]) for x in TERMS}
        lines.append(f"{m:16s} " + '  '.join(f"{x[2:]} {v:7.1f}" for x, v in c.items()) + f"  net {sum(c.values()):6.1f}")
    text = '\n'.join(lines)
    (out / 'test_stats.txt').write_text(text + '\n')
    print(text)


# =====================================================================================================================
# 7. Main
# =====================================================================================================================

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, default=ROOT / 'final-results' / 'data')
    ap.add_argument('--out', type=Path, default=ROOT / 'final-results' / 'graphs' / 'testing')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t = read_tests(a.data)
    band_figures(t, a.out)
    reward_split(t, a.out)
    reward_gain(t, a.out)
    test_stats(t, a.out)

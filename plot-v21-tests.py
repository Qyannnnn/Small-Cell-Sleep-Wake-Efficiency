"""v21 test graphs and tables in the same layout as the training graphs (plot-v21-training.py), x = test episode.

Test sets (every chosen model of the 5 training seeds; PPO with sampled actions; Always ACTIVE = one run, the same
test episodes, so it is the reference for every seed):
  1-test-seeds-random  MAIN: 150 test seeds, load U(0.1, 1) per seed -> x = test seed 0-149 (one 128 ms episode each)
  2-load0.3 / 3-load0.5 / 4-load1.0  the same seeds at a fixed load (effect of load: graphs/09_load_effect.png)
  5-milan  the Milan week, 7 days x 144 episodes -> x = 10-minute slot 0-1007 (day after day)
Graphs per set (v9 look: bold = mean of the 5 seeds, band = lowest to highest seed, Always ACTIVE dashed): 01 reward
(real units), 02 served SINR + class lines, 03/04 SBS power consumption / EE (% of Always ACTIVE), 05 packet drop,
07 SBS EE, 08 reward split (horizontal stacked bars: gains right of 0, penalties left, net diamond); plus
graphs/08_reward_split_random_vs_milan.png (test seeds and Milan side by side). No watts graph (user 16 Nov: power as % of Always ACTIVE). Moving average CENTRED (it is not a learning curve): 11 test episodes, 7 for Milan.
Table per set (test_tables.txt, csv/test_summary.csv): mean over all test episodes per seed, then over the 5 seeds.

Usage: python3 plot-v21-tests.py --ts 20261112-2115 --out results/v21-test-graphs_<ts>"""
import argparse
import functools
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE / 'results'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# The training-graph functions, switched to test episodes (no warm-up band, own x label and moving average).
tr = load('tr', HERE / 'plot-v21-training.py')
pem = load('pem', HERE / 'plot-episode-metrics.py')
tr.XLABEL, tr.WARMUP = 'Test episode', 0
METHODS = ['fed-ddqn', 'fed-ppo', 'fed-qlearning', 'ind-ddqn']
MILAN_DAYS = [f'2013-11-{d:02d}' for d in range(4, 11)]


# ---- read one test set: {(method, seed): per-episode table} ----
# A model's test folder is <method>-seed<s> (random / fixed-load sets) or <method>-seed<s>-lmilan-<day> (Milan);
# Always ACTIVE has no training seed, so its one run is stored under every seed (same episodes and traffic).
def read_set(folder_of, seeds):
    runs = {}
    for m in METHODS:
        for s in seeds:
            runs[(m, s)] = folder_of(f'{m}-seed{s}')
    aa = folder_of('always-active')
    for s in seeds:
        runs[('always-active', s)] = aa
    return runs


def plain(eval_dir):
    return lambda name: tr.per_episode(eval_dir / name)


# Milan: the 7 days one after the other, so episode = day x 144 + episode of the day (0-1007).
def milan(eval_dir):
    def read(name):
        days = []
        for i, d in enumerate(MILAN_DAYS):
            df = tr.per_episode(eval_dir / f'{name}-lmilan-{d}')
            df.index = df.index + i * 144
            days.append(df)
        return pd.concat(days)
    return read


# ---- table: whole test set ----
# Per seed the mean over all test episodes, then the mean over the 5 seeds (min-max over the seeds in brackets).
# "episodes > 5%" = test episodes whose drop (mean of the 5 seeds) is above the 5% QoS limit.
COLS = ['reward', 'power_w', 'drop_pct', 'ee_mbit_per_j', 'served_sinr_db', 'active_pct', *tr.TERMS]


def table(set_name, runs):
    rows = []
    for m in [*METHODS, 'always-active']:
        per_seed = {s: df[COLS].mean() for (mm, s), df in runs.items() if mm == m}
        t = pd.DataFrame(per_seed).T
        drop_ep = pd.concat([df['drop_pct'] for (mm, s), df in runs.items() if mm == m], axis=1).mean(axis=1)
        row = dict(set=set_name, method=tr.LABEL[m], seeds=len(t), episodes=len(drop_ep), **t.mean().to_dict(),
                   reward_min=t['reward'].min(), reward_max=t['reward'].max(),
                   drop_min=t['drop_pct'].min(), drop_max=t['drop_pct'].max(),
                   episodes_over_5pct=int((drop_ep > 5).sum()))
        if m != 'always-active':
            base = {s: runs[('always-active', s)][COLS].mean() for s in per_seed}
            row['energy_pct_of_aa'] = np.mean([100 * t.loc[s, 'power_w'] / b['power_w'] for s, b in base.items()])
            row['ee_pct_of_aa'] = np.mean([100 * t.loc[s, 'ee_mbit_per_j'] / b['ee_mbit_per_j'] for s, b in base.items()])
        rows.append(row)
    return pd.DataFrame(rows)


def text(tab):
    def f(v, fmt):
        return '-' if v is None or pd.isna(v) else format(v, fmt)

    lines = []
    for set_name, part in tab.groupby('set', sort=False):
        n = int(part['episodes'].iloc[0])
        lines += [f'== {set_name} ({n} test episodes)',
                  f"{'method':22s} {'reward':>22s} {'power W':>8s} {'power %AA':>10s} {'EE Mbit/J':>9s} {'EE %AA':>7s} "
                  f"{'drop %':>17s} {'ep >5%':>7s} {'SINR dB':>8s} {'ACTIVE %':>8s}"]
        for _, r in part.iterrows():
            lines.append(f"{r['method']:22s} {f(r['reward'], '7.1f')} ({f(r['reward_min'], '6.1f')}..{f(r['reward_max'], '6.1f')}) "
                         f"{f(r['power_w'], '8.2f')} {f(r.get('energy_pct_of_aa'), '10.1f')} {f(r['ee_mbit_per_j'], '9.3f')} "
                         f"{f(r.get('ee_pct_of_aa'), '7.1f')} {f(r['drop_pct'], '5.2f')} ({f(r['drop_min'], '4.1f')}..{f(r['drop_max'], '4.1f')}) "
                         f"{r['episodes_over_5pct']:7d} {f(r['served_sinr_db'], '8.1f')} {f(r['active_pct'], '8.1f')}")
        lines += ['', f"{'reward split':22s} " + ' '.join(f'{tr.TERMS[t][0]:>15s}' for t in tr.TERMS) + f" {'reward':>8s}"]
        for _, r in part.iterrows():
            lines.append(f"{r['method']:22s} " + ' '.join(f"{f(r[t], '15.1f')}" for t in tr.TERMS) + f" {f(r['reward'], '8.1f')}")
        lines.append('')
    return lines


# ---- reward and packet drop of one test set as bars (user, 19 Nov 2026) ----
# Per test seed these two jump with each seed's radio conditions, also for Always ACTIVE (pilot 19 Nov: a hard seed
# stays hard even in 8x longer episodes), so they are shown as one bar per method: mean over all test episodes,
# whisker = lowest to highest of the 5 trained models. Power and EE stay as per-seed lines (% of Always ACTIVE).
def reward_drop_bars(part, tag, out):
    import matplotlib.pyplot as plt
    methods = [*METHODS, 'always-active']
    rows = [part[part['method'] == tr.LABEL[m]].iloc[0] for m in methods]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (k, lo, hi, label) in zip(axes, (('reward', 'reward_min', 'reward_max', 'Reward (points per SBS per step)'),
                                             ('drop_pct', 'drop_min', 'drop_max', 'Packet drop (%)'))):
        y = [r[k] for r in rows]
        err = np.clip([[r[k] - r[lo] for r in rows], [r[hi] - r[k] for r in rows]], 0, None)
        x = np.arange(len(methods))
        ax.bar(x, y, 0.65, yerr=err, capsize=4, color=[tr.COLOR[m] for m in methods], zorder=3)
        for xv, yv, top in zip(x, y, np.array(y) + err[1]):
            ax.annotate(f'{yv:.1f}', (xv, top), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([tr.LABEL[m].replace(' ', '\n', 1) for m in methods], fontsize=8)
        ax.set_ylabel(label)
        ax.grid(alpha=.3, axis='y', zorder=0)
    axes[1].axhline(5, color='red', ls=':', lw=1.2, zorder=4)
    axes[1].text(1.0, 5, ' QoS limit 5%', color='red', va='bottom', fontsize=8, transform=axes[1].get_yaxis_transform())
    axes[0].set_title(f'Test reward ({tag})', fontsize=11)
    axes[1].set_title(f'Packet drop ({tag})', fontsize=11)
    fig.text(0.5, 0.01, 'Bar = mean over all test episodes and the 5 trained models; whisker = lowest to highest model',
             ha='center', fontsize=8, color='#555555')
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / '10_reward_drop_bars.png', dpi=150)
    plt.close(fig)


# ---- power consumption, EE and served SINR of one test set as bars (user, 19 Nov 2026: bar version too) ----
# Same layout as reward_drop_bars: per trained model the mean over all test episodes, bar = mean of the 5 models,
# whisker = lowest to highest model. Power as % of Always ACTIVE on the same episodes (ratio of means, as the
# tables); EE in Mbit/J and served SINR in dB with Always ACTIVE as its own bar.
def power_ee_sinr_bars(runs, tag, out):
    import matplotlib.pyplot as plt
    methods = [*METHODS, 'always-active']
    per_model = {m: [df[['power_w', 'ee_mbit_per_j', 'served_sinr_db']].mean() for (mm, _), df in runs.items() if mm == m]
                 for m in methods}
    aa_power = np.mean([v['power_w'] for v in per_model['always-active']])
    panels = (('power', 'SBS power consumption (% of Always ACTIVE)', lambda v: 100 * v['power_w'] / aa_power),
              ('ee', 'SBS EE (Mbit/J)', lambda v: v['ee_mbit_per_j']),
              ('sinr', 'Served SINR (dB)', lambda v: v['served_sinr_db']))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    x = np.arange(len(methods))
    for ax, (_, label, f) in zip(axes, panels):
        vals = [[f(v) for v in per_model[m]] for m in methods]
        y = np.array([np.mean(v) for v in vals])
        err = np.clip([y - [min(v) for v in vals], [max(v) for v in vals] - y], 0, None)
        ax.bar(x, y, 0.65, yerr=err, capsize=4, color=[tr.COLOR[m] for m in methods], zorder=3)
        for xv, yv, top in zip(x, y, y + err[1]):
            ax.annotate(f'{yv:.1f}' if yv >= 10 else f'{yv:.2f}', (xv, top), xytext=(0, 2), textcoords='offset points',
                        ha='center', fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([tr.LABEL[m].replace(' ', '\n', 1) for m in methods], fontsize=8)
        ax.set_ylabel(label)
        ax.set_title(f'{label.split(" (")[0]} ({tag})', fontsize=11)
        ax.grid(alpha=.3, axis='y', zorder=0)
    fig.text(0.5, 0.01, 'Bar = mean over all test episodes and the 5 trained models; whisker = lowest to highest model',
             ha='center', fontsize=8, color='#555555')
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / '11_power_ee_sinr_bars.png', dpi=150)
    plt.close(fig)


# ---- effect of traffic load: energy saving and packet drop at the fixed loads 0.3 / 0.5 / 1.0 ----
# Grouped bars, one bar per method at each load, from the test tables (mean of the 5 training seeds; drop whiskers =
# lowest to highest seed). Saving = 100 - power as % of Always ACTIVE; Always ACTIVE saves 0 by definition.
LOAD_SETS = {'2-load0.3': '0.3', '3-load0.5': '0.5', '4-load1.0': '1.0'}


def load_effect(tab, out):
    import matplotlib.pyplot as plt
    loads = list(LOAD_SETS.values())
    x = np.arange(len(loads))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: energy saving (agents only); right: packet drop (agents + Always ACTIVE) with the 5% QoS line.
    for ax, methods, col, label in ((a1, METHODS, 'saving', 'SBS energy saving (% vs Always ACTIVE)'),
                                    (a2, [*METHODS, 'always-active'], 'drop_pct', 'Packet drop (%)')):
        w = 0.8 / len(methods)
        for i, m in enumerate(methods):
            rows = [tab[(tab['set'] == s) & (tab['method'] == tr.LABEL[m])].iloc[0] for s in LOAD_SETS]
            y = [100 - r['energy_pct_of_aa'] if col == 'saving' else r['drop_pct'] for r in rows]
            err = None
            if col == 'drop_pct':
                err = np.clip([[r['drop_pct'] - r['drop_min'] for r in rows], [r['drop_max'] - r['drop_pct'] for r in rows]], 0, None)
            xs = x - 0.4 + w * (i + 0.5)
            ax.bar(xs, y, w * 0.9, yerr=err, capsize=3, color=tr.COLOR[m], label=tr.LABEL[m], zorder=3)
            # Value label above the bar, or above the whisker when there is one, so the whisker never crosses it.
            tops = y if err is None else [yv + e for yv, e in zip(y, err[1])]
            for xv, yv, top in zip(xs, y, tops):
                ax.annotate(f'{yv:.1f}', (xv, top), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([f'Load {l}' for l in loads])
        ax.set_ylabel(label)
        ax.grid(alpha=.3, axis='y', zorder=0)
    a2.axhline(5, color='red', ls=':', lw=1.2, zorder=4)
    a2.text(1.0, 5, ' QoS limit 5%', color='red', va='bottom', fontsize=8, transform=a2.get_yaxis_transform())
    a1.set_title('Energy saving vs traffic load', fontsize=11)
    a2.set_title('Packet drop vs traffic load', fontsize=11)
    handles, labels = a2.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=9, ncol=len(labels), loc='lower center', frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / '09_load_effect.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ts', default='20261112-2115', help='Time stamp of the v21 run folders')
    ap.add_argument('--seeds', nargs='+', default=['13', '10013', '20013', '30013', '40013'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--no-milan', action='store_true',
                    help='Leave out the Milan week (e.g. while its tests are still running); the 150-seed sets only')
    # v21q4 (21 Nov 2026): the Q-learning rerun has its own folder names (run-v21.py --name / --final-name).
    ap.add_argument('--name', default='v21', help='Test set folders test-seeds-<name>[-load<L>]_<ts>')
    ap.add_argument('--final-name', default='final-v21-sinr-reward', help='Final run folder <final-name>_<ts> (Milan tests)')
    args = ap.parse_args()
    (args.out / 'csv').mkdir(parents=True, exist_ok=True)

    # ---- the five test sets: folder reader, moving-average window, title suffix, x label ----
    # Main test (user's final choice, 19 Nov 2026): the 150 test seeds with a random load 0.1-1 each (as in training,
    # a new load every episode). Fixed loads 0.3 / 0.5 / 1.0 show the effect of load; the Milan week = real traffic.
    SEED_X, MILAN_X = 'Test seed', 'Milan episode (10-minute slot, 4-10 Nov 2013)'
    SETS = {
        '1-test-seeds-random': (plain(R / f'test-seeds-{args.name}_{args.ts}' / 'evaluation'), 11, 'random load 0.1-1', SEED_X),
        '2-load0.3': (plain(R / f'test-seeds-{args.name}-load0.3_{args.ts}' / 'evaluation'), 11, 'load 0.3', SEED_X),
        '3-load0.5': (plain(R / f'test-seeds-{args.name}-load0.5_{args.ts}' / 'evaluation'), 11, 'load 0.5', SEED_X),
        '4-load1.0': (plain(R / f'test-seeds-{args.name}-load1.0_{args.ts}' / 'evaluation'), 11, 'load 1.0', SEED_X),
        '5-milan': (milan(R / f'{args.final_name}_{args.ts}' / 'evaluation'), 7, 'Milan week', MILAN_X)}

    # ---- optional: skip the Milan week (its tests finish last) ----
    if args.no_milan:
        del SETS['5-milan']

    tabs, kept = [], {}
    for name, (folder_of, win, tag, xlabel) in SETS.items():
        runs = read_set(folder_of, args.seeds)
        G = args.out / 'graphs' / name
        G.mkdir(parents=True, exist_ok=True)
        tr.smooth = functools.partial(pem.smooth, window=win, centered=True)
        tr.XLABEL = xlabel

        # ---- graphs: same as training, titles say which test set ----
        tr.figure(runs, 'reward', 'Reward (points per SBS per step)', f'Test reward ({tag})', '01_reward.png', G)
        tr.figure(runs, 'served_sinr_db', 'Served SINR (dB)', f'Served SINR ({tag})', '02_served_sinr.png', G,
                  classes=True, ylim=(-3, 30))
        # Power consumption as % of Always ACTIVE only (user, 16 Nov): over the same test episodes % of energy = % of
        # power, so one graph; no separate watts graph for the tests (the watts are in test_tables.txt).
        tr.figure(runs, 'power_w', 'SBS power consumption (% of Always ACTIVE)', f'SBS power consumption vs Always ACTIVE ({tag})',
                  '03_power_pct.png', G, pct=True)
        # EE in real units only (user, 19 Nov 2026: "% of Always ACTIVE only for power consumption") -> 07_ee below.
        tr.figure(runs, 'drop_pct', 'Packet drop (%)', f'Packet drop ({tag})', '05_packet_drop.png', G,
                  hlines=[(5, 'QoS limit 5%')])
        tr.figure(runs, 'ee_mbit_per_j', 'SBS EE (Mbit/J)', f'SBS energy efficiency ({tag})', '07_ee.png', G)
        n = min(len(df) for df in runs.values())  # test episodes in this set (150, Milan 1008)
        tr.reward_split(runs, G, {f'all {n} test episodes ({tag})': (0, n - 1)})
        kept[name] = (runs, n)

        # ---- per-episode data and the table of this set ----
        pd.concat({k: v for k, v in runs.items()}, names=['method', 'seed', 'episode']).to_csv(
            args.out / 'csv' / f'test_episodes_{name}.csv')
        tabs.append(table(name, runs))
        reward_drop_bars(tabs[-1], tag, G)
        power_ee_sinr_bars(runs, tag, G)
        print('done', name, flush=True)

    # ---- reward split, main test seeds next to the real Milan week (one figure, as the user's example) ----
    if '5-milan' in kept:
        (rr, nr), (rm, nm) = kept['1-test-seeds-random'], kept['5-milan']
        tr.reward_split(None, args.out / 'graphs', fname='08_reward_split_test_vs_milan.png',
                        panels={f'Synthetic test seeds, random load 0.1-1 ({nr} seeds)': (rr, 0, nr - 1),
                                f'Real Milan traffic, 4-10 Nov 2013 ({nm} episodes)': (rm, 0, nm - 1)})

    tab = pd.concat(tabs)
    load_effect(tab, args.out / 'graphs')
    tab.to_csv(args.out / 'csv' / 'test_summary.csv', index=False)
    lines = ['v21 tests: mean over all test episodes per training seed, then over the 5 seeds (min-max over the seeds',
             'in brackets). Reward = real units per SBS per step. Power / EE % = of Always ACTIVE on the same episodes.',
             'ep >5% = test episodes whose drop (mean of the 5 seeds) is above the 5% QoS limit. SINR = served SINR.', '',
             *text(tab)]
    (args.out / 'test_tables.txt').write_text('\n'.join(lines))
    print('\n'.join(lines))

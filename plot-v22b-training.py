"""v22b training graphs, tables and convergence check (26 Nov 2026), in the same look as the v21 report graphs.

Reuses plot-v21-training.py (v9 style: 25-episode moving average, bold = mean of the 5 seeds, band = lowest to highest
seed) with the v22b changes:
  * 1500-byte packets (SBS energy efficiency), 1,000 training episodes, five methods (independent PPO added);
  * windows first 50 / middle 50 / last 50 = episodes 0-49 / 475-524 / 950-999;
  * Always ACTIVE replay of the training episodes is stored in chunks of 100 episodes
    (final-v22b_<ts>/replay/always-active-seed<s>-ep<first>) and merged here.
Graphs (agents only, real units): 01 reward, 02 served SINR with the SINR classes, 03 SBS power, 04 SBS EE, 05 packet
drop, 08 reward split over the last 50 episodes; plus 09 reward gain over Always ACTIVE (same episodes), which removes
the random training load and is the convergence measure.
Convergence check (convergence.txt): per method the slope of the seed-mean reward gain over Always ACTIVE over the last
150 episodes (least squares, points per 100 episodes); "flat" if |slope| <= 37 per 100 episodes (rule set on 24 Nov).

PPO fix (27 Nov 2026): the retrained PPO runs are read from their own folders inside the final run:
  training-ppo-fix/          PPO + value normalisation              (method keys fed-ppo-vn, ind-ppo-vn)
  training-ppo-fix-ent0.05/  PPO + value normalisation + entropy 0.05 (fed-ppo-vne, ind-ppo-vne)
They use the same seeds and the same training load per episode as the original runs (check_loads.py), so the same
Always ACTIVE replay is their baseline. --set chooses what one graph set shows:
  original     the 5 original methods (as 26 Nov)
  all-<fix>    DDQN, Q-learning and PPO = the fix <fix> (vn or vne) instead of the original PPO
  ppo-compare  PPO only: original vs + value norm vs + value norm + entropy 0.05, federated and independent
               (ppo-compare-fed / ppo-compare-ind: one of the two, 3 lines, easier to read)

Usage: .venv/bin/python plot-v22b-training.py --final-dir results/final-v22b_20261125-1338 --out results/<new folder>
       [--set original | all-vn | all-vne | ppo-compare]
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- the v21 graph code with the v22b settings ----

tr = load('tr', HERE / 'plot-v21-training.py')
tr.PACKET_BITS = 1500 * 8
tr.LABEL = {'fed-ddqn': 'Federated DDQN', 'ind-ddqn': 'Independent DDQN', 'fed-ppo': 'Federated PPO',
            'ind-ppo': 'Independent PPO', 'fed-qlearning': 'Federated Q-learning', 'always-active': 'Always ACTIVE'}
tr.COLOR = {'fed-ddqn': '#1f77b4', 'ind-ddqn': '#ff7f0e', 'fed-ppo': '#2ca02c', 'ind-ppo': '#d62728',
            'fed-qlearning': '#9467bd', 'always-active': '#333333'}
tr.WINDOWS = {'first 50 (ep 0-49)': (0, 49), 'middle 50 (ep 475-524)': (475, 524), 'last 50 (ep 950-999)': (950, 999)}
SLOPE_LIMIT = 37            # points per 100 episodes (convergence rule, 24 Nov 2026)


# ---- PPO-fix runs and the graph sets ----

FIX_FOLDERS = {'vn': 'training-ppo-fix', 'vne': 'training-ppo-fix-ent0.05'}
FIX_LABEL = {'vn': '+ value norm', 'vne': '+ value norm + entropy 0.05'}
PPO_COMPARE = {  # method key: (label, colour) - original PPO vs the two fixes
    'fed-ppo': ('Federated PPO (original)', '#98df8a'), 'ind-ppo': ('Independent PPO (original)', '#ff9896'),
    'fed-ppo-vn': ('Federated PPO + value norm', '#2ca02c'), 'ind-ppo-vn': ('Independent PPO + value norm', '#d62728'),
    'fed-ppo-vne': ('Federated PPO + value norm + ent 0.05', '#17becf'),
    'ind-ppo-vne': ('Independent PPO + value norm + ent 0.05', '#8c564b')}


def choose_set(name):
    """Set tr.LABEL / tr.COLOR (they decide which methods every graph and table shows) for one graph set; returns
    {method key in the graphs: (folder inside the final run, method name of the run folders)}."""
    base = {m: ('training', m) for m in ('fed-ddqn', 'ind-ddqn', 'fed-ppo', 'ind-ppo', 'fed-qlearning')}
    if name == 'original':
        return base
    if name.startswith('all-'):
        fix = name[4:]
        tr.LABEL['fed-ppo'] = f'Federated PPO {FIX_LABEL[fix]}'
        tr.LABEL['ind-ppo'] = f'Independent PPO {FIX_LABEL[fix]}'
        return {**base, 'fed-ppo': (FIX_FOLDERS[fix], 'fed-ppo'), 'ind-ppo': (FIX_FOLDERS[fix], 'ind-ppo')}
    if name.startswith('ppo-compare'):      # ppo-compare (all 6), ppo-compare-fed, ppo-compare-ind (3 lines each)
        keep = {'ppo-compare': ('fed-', 'ind-'), 'ppo-compare-fed': ('fed-',), 'ppo-compare-ind': ('ind-',)}[name]
        chosen = {k: v for k, v in PPO_COMPARE.items() if k.startswith(keep)}
        tr.LABEL = {k: v[0] for k, v in chosen.items()} | {'always-active': 'Always ACTIVE'}
        tr.COLOR = {k: v[1] for k, v in chosen.items()} | {'always-active': '#333333'}
        where = {'fed-ppo': ('training', 'fed-ppo'), 'ind-ppo': ('training', 'ind-ppo'),
                 'fed-ppo-vn': (FIX_FOLDERS['vn'], 'fed-ppo'), 'ind-ppo-vn': (FIX_FOLDERS['vn'], 'ind-ppo'),
                 'fed-ppo-vne': (FIX_FOLDERS['vne'], 'fed-ppo'), 'ind-ppo-vne': (FIX_FOLDERS['vne'], 'ind-ppo')}
        return {k: where[k] for k in chosen}
    raise SystemExit(f'unknown --set {name}')


# ---- Always ACTIVE replay: chunks of 100 training episodes -> one table per seed ----

def replay(final_dir, seed):
    parts = []
    for d in sorted((final_dir / 'replay').glob(f'always-active-seed{seed}-ep*')):
        if d.is_dir():
            df = tr.per_episode(d)
            df.index = df.index + int(d.name.rsplit('-ep', 1)[1])
            parts.append(df)
    return pd.concat(parts).sort_index()


# ---- reward gain over Always ACTIVE and the convergence slope ----

def gain_series(runs, method):
    rows = []
    for (m, s), df in runs.items():
        if m == method and ('always-active', s) in runs:
            rows.append((df['reward'] - runs[('always-active', s)]['reward']).rename(s))
    return pd.concat(rows, axis=1).sort_index() if rows else None


def convergence(runs, out, n_ep):
    lines = ['Convergence check: reward gain over Always ACTIVE on the same training episodes (removes the random load).',
             f'Slope over the last 150 episodes ({n_ep - 150}-{n_ep - 1}), least squares on the seed-mean gain, '
             f'points per 100 episodes; flat if |slope| <= {SLOPE_LIMIT}.', '',
             f"{'method':22s} {'gain last 150':>13s} {'slope /100 ep':>14s}  verdict   per-seed slopes"]
    for m in tr.LABEL:
        if m == 'always-active':
            continue
        g = gain_series(runs, m)
        if g is None:
            continue
        last = g.loc[n_ep - 150:n_ep - 1]
        mean = last.mean(axis=1).dropna()           # an episode truncated by the ns-3 crash is missing (NaN)
        slope = 100 * np.polyfit(mean.index.to_numpy(float), mean.to_numpy(float), 1)[0]
        seeds = ' '.join(f'{100 * np.polyfit(c.dropna().index.to_numpy(float), c.dropna().to_numpy(float), 1)[0]:+6.1f}'
                         if c.notna().sum() >= 10 else '   n/a' for _, c in last.items())   # n/a: run unfinished
        verdict = 'flat' if abs(slope) <= SLOPE_LIMIT else 'NOT flat'
        lines.append(f"{tr.LABEL[m]:22s} {last.mean(axis=1).mean():13.1f} {slope:+14.1f}  {verdict:8s}  {seeds}")
    text = '\n'.join(lines)
    print(text)
    (out / 'convergence.txt').write_text(text + '\n')


def gain_figure(runs, out):
    """09: reward gain over Always ACTIVE per training episode (same look as the other graphs)."""
    gains = {}
    for m in tr.LABEL:
        g = gain_series(runs, m) if m != 'always-active' else None
        if g is not None:
            for s in g.columns:
                gains[(m, s)] = pd.DataFrame({'gain': g[s]})
    return tr.figure(gains, 'gain', 'Reward gain over Always ACTIVE (points per SBS per step)',
                     'Training reward gain over Always ACTIVE', '09_reward_gain_over_aa.png', out / 'graphs',
                     hlines=[(0, 'Always ACTIVE')])


# ---- main ----

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--final-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--set', default='original', help='original | all-vn | all-vne | ppo-compare')
    args = ap.parse_args()
    G = args.out / 'graphs'
    G.mkdir(parents=True, exist_ok=True)
    (args.out / 'csv').mkdir(exist_ok=True)

    runs = {}
    for key, (folder, method) in choose_set(args.set).items():
        for p in sorted(d for d in (args.final_dir / folder).glob(f'{method}-seed*') if d.is_dir()):
            runs[(key, p.name.rsplit('-seed', 1)[1])] = tr.per_episode(p)
            print('read', folder, p.name, flush=True)
    for s in sorted({s for _, s in runs}):
        runs[('always-active', s)] = replay(args.final_dir, s)
    pd.concat(runs, names=['method', 'seed', 'episode']).to_csv(args.out / 'csv' / 'training_episodes.csv')

    agents = {k: v for k, v in runs.items() if k[0] != 'always-active'}
    n_ep = 1000
    made = [tr.figure(agents, 'reward', 'Reward (points per SBS per step)', 'Training reward', '01_reward.png', G),
            tr.figure(agents, 'served_sinr_db', 'Served SINR (dB)', 'Served SINR', '02_served_sinr.png', G,
                      classes=True, ylim=(-3, 45)),
            tr.figure(agents, 'power_w', 'SBS power consumption (W)', 'SBS power consumption', '03_sbs_power.png', G),
            tr.figure(agents, 'ee_mbit_per_j', 'SBS EE (Mbit/J)', 'SBS energy efficiency', '04_ee.png', G),
            tr.figure(agents, 'drop_pct', 'Packet drop (%)', 'Packet drop', '05_packet_drop.png', G,
                      hlines=[(5, 'QoS limit 5%')]),
            tr.reward_split(agents, G, {f'last 50 training episodes ({n_ep - 50}-{n_ep - 1}, converged)':
                                        (n_ep - 50, n_ep - 1)}),
            gain_figure(runs, args.out)]
    tr.tables(runs, args.out)
    t = args.out / 'training_tables.txt'
    t.write_text(t.read_text().replace('v21 training', 'v22b training (1,000 episodes, 50 UEs, 1500-byte packets)'))
    convergence(runs, args.out, n_ep)
    print('written', ', '.join(made))

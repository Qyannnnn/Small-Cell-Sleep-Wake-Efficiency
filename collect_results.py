"""Collect the results of run_experiment.py into final-results/ (small enough to share; the raw folder is ~60 GB).

Writes:
  data/training_episodes.csv      one row per training episode of every run (4 methods x 5 seeds) and of Always
                                  ACTIVE replayed on the same episodes
  data/test_episodes_load0.3.csv  one row per test episode (150 test seeds, load 0.3) of every final model and of
                                  Always ACTIVE, with the per-user downlink SINR
  models/<method>-seed<s>/agent-<i>.pt   the final model of each of the 5 SBS agents (the tested model)
  configs/                        experiment.json and the config.json of every training run
An episode counts only when all 5 SBSs finished all 128 steps (a few interrupted episodes are left out).
Then draw the graphs with plots/training_graphs.py and plots/testing_graphs.py.

Usage: .venv/bin/python collect_results.py --run-dir results/final [--out final-results]
"""
import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


# =====================================================================================================================
# 1. Settings
# =====================================================================================================================

METHODS = ['fed-ddqn', 'ind-ddqn', 'fed-ppo', 'fed-qlearning']
SEEDS = [13, 10013, 20013, 30013, 40013]
N_SBS, STEPS, STEP_S = 5, 128, 0.001
PACKET_BITS = 1500 * 8
TERMS = ['r_energy', 'r_throughput', 'r_loss', 'r_delay', 'r_switching']
MODES = ['active', 'sm1', 'sm2', 'sm3']
# One line per user at the end of each episode in the simulator log (environment/training_controller.h).
UE_LINE = re.compile(r'UE_SUMMARY ue=\d+ sbs=\d+ sinr_db=(\S+) delivered=\d+ dropped=\d+ mbs_sinr_db=(\S+)')


# =====================================================================================================================
# 2. One run folder -> one row per episode
# =====================================================================================================================

def per_episode(run_dir):
    """episodes.csv has one row per SBS per episode; served SINR and the reward terms come from steps.csv."""
    e = pd.read_csv(run_dir / 'episodes.csv')
    g = e.groupby('episode')
    out = pd.DataFrame({'sbs_rows': g.size(), 'steps': g['steps'].sum(), 'reward': g['mean_reward'].mean(),
                        'energy_j': g['modeled_energy_j'].sum(), 'delivered': g['delivered_packets'].sum(),
                        'dropped': g['dropped_packets'].sum(), 'active': g['action_active'].sum()})
    out = out[(out['sbs_rows'] == N_SBS) & (out['steps'] == N_SBS * STEPS)].copy()
    out['power_w'] = out['energy_j'] / (out['steps'] * STEP_S)
    out['drop_pct'] = 100 * out['dropped'] / (out['delivered'] + out['dropped']).clip(lower=1)
    out['ee_mbit_per_j'] = out['delivered'] * PACKET_BITS / out['energy_j'] / 1e6
    out['active_pct'] = 100 * out['active'] / out['steps']
    s = pd.read_csv(run_dir / 'steps.csv', usecols=['episode', 'served_sinr_db', *TERMS])
    out['served_sinr_db'] = s.dropna(subset=['served_sinr_db']).groupby('episode')['served_sinr_db'].mean()
    for t in TERMS:
        out[t] = s.groupby('episode')[t].mean()
    return out


def mode_shares(run_dir, out):
    """Share of SBS steps in each mode (training runs)."""
    e = pd.read_csv(run_dir / 'episodes.csv')
    g = e.groupby('episode')
    for k in MODES:
        out[f'{k}_pct'] = 100 * g[f'action_{k}'].sum() / g['steps'].sum()
    out['load'] = g['load'].first()
    return out


def user_sinr(run_dir):
    """Mean downlink SINR of the users in each episode, on the serving link: the SBS link while the SBS served the
    user, otherwise the MBS link (a sleeping SBS hands its users to the MBS)."""
    out = {}
    for f in run_dir.glob('simulator-*.stderr'):
        vals = []
        for sbs, mbs in UE_LINE.findall(f.read_text(errors='ignore')):
            sbs, mbs = float(sbs), float(mbs)
            if sbs > -999:
                vals.append(sbs)
            elif mbs > -999:
                vals.append(mbs)
        if vals:
            out[int(f.stem.split('-')[1])] = float(np.mean(vals))
    return pd.Series(out, dtype=float)


def finished(run_dir):
    p = run_dir / 'summary.json'
    return p.exists() and '"PASS"' in p.read_text()


# =====================================================================================================================
# 3. Training episodes (and Always ACTIVE on the same episodes)
# =====================================================================================================================

def training_table(run):
    rows = []
    for method in METHODS:
        for s in SEEDS:
            d = run / 'training' / f'{method}-seed{s}'
            rows.append(mode_shares(d, per_episode(d)).assign(method=method, seed=s))
    for s in SEEDS:
        parts = []
        for d in sorted((run / 'replay').glob(f'always-active-seed{s}-ep*')):
            if d.is_dir():
                df = per_episode(d)
                df.index = df.index + int(d.name.rsplit('-ep', 1)[1])   # replay chunks of 100 episodes
                parts.append(df)
        rows.append(pd.concat(parts).sort_index().assign(method='always-active', seed=s))
    train = pd.concat(rows).rename_axis('episode').reset_index()
    loads = train[train['method'] == 'fed-ddqn'][['seed', 'episode', 'load']]   # same loads for every method
    return train.drop(columns='load').merge(loads, on=['seed', 'episode'], how='left')


# =====================================================================================================================
# 4. Test episodes
# =====================================================================================================================

def test_table(run):
    rows = []
    for name, method, seed in [('always-active', 'always-active', '')] + \
                              [(f'{m}-seed{s}', m, s) for m in sorted(METHODS) if m != 'ind-ddqn' for s in
                               sorted(SEEDS, key=str)]:
        d = run / 'tests' / name
        if not finished(d):
            raise SystemExit(f'test not finished: {d}')
        df = per_episode(d)
        df['user_sinr_db'] = user_sinr(d).reindex(df.index)
        df['power_total_w'] = df['power_w'] * N_SBS
        df['ee_kbit_per_j'] = df['ee_mbit_per_j'] * 1000
        rows.append(df.sort_index().assign(method=method, seed=seed))
    return pd.concat(rows).rename_axis('test_seed_index').reset_index()


# =====================================================================================================================
# 5. Models and configs
# =====================================================================================================================

def copy_relative(src, dst):
    """Copy a text file with this machine's folders written as paths relative to the project."""
    text = src.read_text()
    text = text.replace(str(HERE) + '/', '').replace(str(HERE), '.')
    text = text.replace(str(HERE.parents[1]) + '/', 'ns-3.40/')
    dst.write_text(text)


def copy_models_and_configs(run, out):
    (out / 'configs').mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        for s in SEEDS:
            src = run / 'training' / f'{method}-seed{s}'
            dst = out / 'models' / f'{method}-seed{s}'
            dst.mkdir(parents=True, exist_ok=True)
            for i in range(N_SBS):   # agent-<i>.pt = the model at the end of training, the one test.py loads
                shutil.copy2(src / f'agent-{i}.pt', dst / f'agent-{i}.pt')
            copy_relative(src / 'config.json', out / 'configs' / f'{method}-seed{s}.json')
    copy_relative(run / 'experiment.json', out / 'configs' / 'experiment.json')


# =====================================================================================================================
# 6. Main
# =====================================================================================================================

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-dir', type=Path, required=True, help='Folder written by run_experiment.py')
    ap.add_argument('--out', type=Path, default=HERE / 'final-results')
    a = ap.parse_args()
    (a.out / 'data').mkdir(parents=True, exist_ok=True)
    train = training_table(a.run_dir)
    train.to_csv(a.out / 'data' / 'training_episodes.csv', index=False, float_format='%.6g')
    print('training episodes', len(train))
    test = test_table(a.run_dir)
    test.to_csv(a.out / 'data' / 'test_episodes_load0.3.csv', index=False, float_format='%.6g')
    print('test episodes', len(test))
    copy_models_and_configs(a.run_dir, a.out)
    print('done', a.out)

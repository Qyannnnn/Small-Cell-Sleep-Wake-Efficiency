"""Build final-results/, the shareable copy of the CP2 final results (23 Dec 2026, for the code submission link).

The raw run folders (results/final-v22b_20261125-1338, about 60 GB of step logs and simulator logs) are too large to
share, so this keeps what the report needs:
  data/training_episodes.csv   one row per training episode of every final run (5 seeds x Fed DDQN, Ind DDQN,
                               Fed PPO, Fed Q-learning) and of Always ACTIVE replayed on the same episodes
  data/test_episodes_load0.3.csv  one row per test episode (150 test seeds, load 0.3) of every final model and of
                               Always ACTIVE, incl. the per-user downlink SINR used in Figure 4.11
  models/<method>-seed<s>/agent-<i>.pt   the final model of each of the 5 SBS agents (the model that was tested)
  configs/                     experiment.json and the config.json of every final training run
  graphs/training, graphs/testing   the Chapter 4 figures and number tables (plot-ch4-training.py, plot-ch4-tests.py)
  calibration/                 summaries and scripts of the calibrations behind Appendix A and Table 4.9
These are the same per-episode values the Chapter 4 scripts compute from the raw folders (incomplete episode records,
at most 6 of the 1,000 episodes of a run, are left out there and here).
Usage: .venv/bin/python export-final-results.py --out final-results
"""
import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
FINAL = HERE / 'results' / 'final-v22b_20261125-1338'
SEEDS = [13, 10013, 20013, 30013, 40013]
TRAIN = {'fed-ddqn': 'training', 'ind-ddqn': 'training', 'fed-ppo': 'training-ppo-fix',
         'fed-qlearning': 'training-q-fix'}
GRAPHS = {'training': HERE / 'results' / 'ch4-training-graphs_20261223',
          'testing': HERE / 'results' / 'ch4-testing-graphs_20261223'}
CALIBRATION = [HERE / 'results' / 'calibration-v22-1500B_20261125-1340',
               HERE / 'results' / 'calibration-v22-mbs-capacity_20261214']


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.argv = [str(path)]
    spec.loader.exec_module(mod)
    return mod


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    (out / 'data').mkdir(exist_ok=True)
    ch4 = load('ch4', HERE / 'plot-ch4-training.py')
    rows = []
    for method, folder in TRAIN.items():
        for s in SEEDS:
            df = ch4.per_episode(FINAL / folder / f'{method}-seed{s}')
            rows.append(df.assign(method=method, seed=s))
    for s in SEEDS:
        df = ch4.replay(FINAL, s)
        rows.append(df.assign(method='always-active', seed=s))
    train = pd.concat(rows).rename_axis('episode').reset_index()
    loads = train[train['method'] == 'fed-ddqn'][['seed', 'episode', 'load']]
    train = train.drop(columns='load').merge(loads, on=['seed', 'episode'], how='left')
    train.to_csv(out / 'data' / 'training_episodes.csv', index=False, float_format='%.6g')
    print('training episodes', len(train))

    tests = load('ch4t', HERE / 'plot-ch4-tests.py')
    t = tests.v22.read_test_set([('load0.3/{n}', 0)])
    rows, seen_aa = [], False
    for (m, s), df in sorted(t.items()):
        if m == 'always-active':          # one baseline run, listed under every seed by the reader: keep it once
            if seen_aa:
                continue
            seen_aa, s = True, ''
        rows.append(df.assign(method=m, seed=s))
    test = pd.concat(rows).rename_axis('test_seed_index').reset_index()
    test.to_csv(out / 'data' / 'test_episodes_load0.3.csv', index=False, float_format='%.6g')
    print('test episodes', len(test))

    for method, folder in TRAIN.items():
        for s in SEEDS:
            src = FINAL / folder / f'{method}-seed{s}'
            dst = out / 'models' / f'{method}-seed{s}'
            dst.mkdir(parents=True, exist_ok=True)
            for f in sorted(src.glob('agent-*-latest.pt')):
                shutil.copy2(f, dst / f.name.replace('-latest', ''))
            (out / 'configs').mkdir(exist_ok=True)
            copy_relative(src / 'config.json', out / 'configs' / f'{method}-seed{s}.json')
    copy_relative(FINAL / 'experiment.json', out / 'configs' / 'experiment.json')

    for name, src in GRAPHS.items():
        shutil.copytree(src, out / 'graphs' / name, dirs_exist_ok=True)
    for src in CALIBRATION:
        dst = out / 'calibration' / src.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.is_file() and f.suffix in ('.txt', '.py', '.sh', '.csv', '.md'):
                copy_relative(f, dst / f.name)
    print('done', out)


def copy_relative(src, dst):
    """Copy a text file with this machine's folder written as a path relative to the repository."""
    here = str(Path(__file__).resolve().parent)
    text = src.read_text()
    text = text.replace(here + '/', '').replace(here, '.')
    text = text.replace(str(Path(here).parents[1]) + '/', 'ns-3.40/')   # ns-3 folder itself
    dst.write_text(text)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    main(ap.parse_args().out)

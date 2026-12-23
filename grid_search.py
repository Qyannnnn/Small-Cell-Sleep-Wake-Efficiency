"""Hyperparameter grid search: grid -> validation -> selection, the same for every algorithm (fair comparison).

  * the same grid budget: 3 hyperparameters x 2 values = 8 settings for each of DDQN, PPO and Q-learning (GRID),
    each trained (federated) with 2 seeds for 1,000 episodes;
  * every grid model is validated at loads 0.3 / 0.5 / 1.0 on validation seeds that are never used for testing;
  * the same selection rule, written before the runs (select_setting): a setting must have converged and be
    feasible (drop <= 4%), then the highest validation reward wins.
Output: results/grid_<time>/selection.txt and selection.json. The final settings are in run_experiment.py.

Usage: .venv/bin/python grid_search.py [--ts YYYYmmdd-HHMM] [--parallel 24] [--smoke] [--until grid|validation]
"""
import argparse
import csv
import itertools
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PY = str(HERE / '.venv/bin/python')

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--ts', default=time.strftime('%Y%m%d-%H%M'), help='Timestamp of the run folders (reuse to continue)')
ap.add_argument('--parallel', type=int, default=24)
ap.add_argument('--smoke', action='store_true', help='Pipeline test: 1 setting per agent, 1 seed, 3 episodes')
ap.add_argument('--until', default='selection', choices=['grid', 'validation', 'selection'])
args = ap.parse_args()


# =====================================================================================================================
# 1. Settings of the grid (fixed before any run)
# =====================================================================================================================

EPISODES = 5 if args.smoke else 1000      # smoke: 640 steps, enough for one PPO update (rollout 500)
GRID_SEEDS = [1013] if args.smoke else [1013, 2013]
VALIDATION = dict(loads=[0.3, 0.5, 1.0], episodes=1 if args.smoke else 5, seed=97000)

# Three hyperparameters x two values per agent = 8 settings each (same budget for every agent); the third
# dimension of every agent controls how fast learning settles.
GRID = {
    'ddqn': dict(learning_rate=[2.5e-4, 5e-4], epsilon_horizon=[40000, 80000], n_step=[8, 16]),
    'ppo': dict(learning_rate=[3e-4, 1e-3], entropy_coef=[0.003, 0.01], lr_final_fraction=[1.0, 0.1]),
    'qlearning': dict(alpha_power=[0.5, 0.7], epsilon_horizon=[10000, 40000], q_init=[40.0, 80.0]),
}
FIXED = {   # the same for every setting of an agent (report Table 3.6)
    'ddqn': dict(gamma=0.99, batch_size=64, replay_capacity=25000, target_sync=500, loss='huber', hidden=[64, 64]),
    'ppo': dict(gamma=0.99, batch_size=64, rollout_length=500, epochs=4, hidden=[64, 64]),
    'qlearning': dict(gamma=0.99, learning_rate=0.05, n_step=1),
}
SHORT = dict(learning_rate='lr', epsilon_horizon='eps', n_step='n', entropy_coef='ent', lr_final_fraction='lrend',
             alpha_power='w', q_init='qi')      # short names for the run folders

# Selection rule (written before the runs):
#   converged : over the last 150 training episodes the mean training reward changes by at most 37 points per
#               100 episodes, for the mean of the seeds and for every seed;
#   feasible  : mean validation drop <= 4% at every validation load (a 1-point margin under the 5% QoS limit);
#   choice    : the highest mean validation reward among converged and feasible settings; if none, among the
#               feasible ones; if none, the lowest worst-load drop.
CONVERGENCE = dict(window=150, max_slope_per_100=37.0)
DROP_LIMIT = 4.0

GRID_DIR = HERE / 'results' / f'grid{"-smoke" if args.smoke else ""}_{args.ts}'
GRID_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================================================================================
# 2. Running many runs in parallel (crash-safe)
# =====================================================================================================================

def say(msg):
    line = f'[{time.strftime("%m-%d %H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(GRID_DIR / 'grid.log', 'a') as f:
        f.write(line + '\n')


def finished(folder):
    p = Path(folder) / 'summary.json'
    return p.exists() and json.loads(p.read_text()).get('status') == 'PASS'


def run_jobs(jobs, label):
    """jobs = [(command, output folder)]; runs the unfinished ones, args.parallel at a time."""
    todo = [(cmd, out) for cmd, out in jobs if not finished(out)]
    say(f'{label}: {len(jobs) - len(todo)} of {len(jobs)} already done, {len(todo)} to run')
    done = [0]

    def one(job):
        cmd, out = job
        log = Path(str(out) + '.stdout')
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, 'a') as f:
            rc = subprocess.run([str(c) for c in cmd], cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode
        done[0] += 1
        if rc or not finished(out):
            say(f'{label}: FAILED {out.name} (exit {rc}, see {log.name})')
        elif done[0] % 10 == 0 or done[0] == len(todo):
            say(f'{label}: {done[0]}/{len(todo)} done')

    with ThreadPoolExecutor(args.parallel) as pool:
        list(pool.map(one, todo))
    failed = [out.name for _, out in jobs if not finished(out)]
    if failed:
        raise SystemExit(f'{label}: {len(failed)} runs did not finish: {failed[:5]}')


def train_cmd(algo, federated, seed, hyper, epsilon_horizon, out):
    cmd = [PY, 'train.py', '--algo', algo, '--seed', seed, '--episodes', EPISODES, '--output', out, '--resume',
           '--epsilon-horizon', epsilon_horizon, '--no-transitions']
    if not federated:
        cmd.append('--independent')
    return cmd + ['--hyper'] + [f'{k}={v}' for k, v in hyper.items()]


def settings(algo):
    """Every grid setting of one agent: (name, agent hyperparameters, epsilon horizon)."""
    keys = list(GRID[algo])
    combos = list(itertools.product(*GRID[algo].values()))[:1 if args.smoke else None]
    for values in combos:
        chosen = dict(zip(keys, values))
        name = '-'.join(f'{SHORT[k]}{v:g}' for k, v in chosen.items())
        horizon = chosen.pop('epsilon_horizon', 40000)
        yield name, {**FIXED[algo], **chosen}, horizon


# =====================================================================================================================
# 3. Phase 1: train every grid setting
# =====================================================================================================================

grid_jobs, grid_runs = [], {}
for algo in GRID:
    for name, hyper, horizon in settings(algo):
        for seed in GRID_SEEDS:
            out = GRID_DIR / algo / f'{name}-seed{seed}'
            grid_runs.setdefault(algo, {}).setdefault(name, dict(hyper=hyper, horizon=horizon, runs=[]))['runs'].append(out)
            grid_jobs.append((train_cmd(algo, True, seed, hyper, horizon, out), out))
(GRID_DIR / 'grid.json').write_text(json.dumps(dict(grid=GRID, fixed=FIXED, seeds=GRID_SEEDS, episodes=EPISODES,
                                                    convergence=CONVERGENCE, drop_limit=DROP_LIMIT,
                                                    validation=VALIDATION), indent=2))
run_jobs(grid_jobs, 'phase 1 grid')
if args.until == 'grid':
    sys.exit()


# =====================================================================================================================
# 4. Phase 2: validate every grid model
# =====================================================================================================================

def eval_cmd(models, load, episodes, seed, out, baseline=False):
    who = ['--baseline'] if baseline else ['--models', models]
    return [PY, 'test.py', *who, '--load', load, '--episodes', episodes, '--seed', seed, '--output', out]


val_jobs = [(eval_cmd(run, load, VALIDATION['episodes'], VALIDATION['seed'], run.parent / 'validation' / f'{run.name}-l{load}'),
             run.parent / 'validation' / f'{run.name}-l{load}')
            for algo in grid_runs for s in grid_runs[algo].values() for run in s['runs'] for load in VALIDATION['loads']]
run_jobs(val_jobs, 'phase 2 validation')
if args.until == 'validation':
    sys.exit()


# =====================================================================================================================
# 5. Phase 3: choose one setting per algorithm
# =====================================================================================================================

def episode_table(run):
    """Per episode: mean reward over the five SBSs and network drop % (episodes.csv, one row per SBS)."""
    by = {}
    for r in csv.DictReader(open(Path(run) / 'episodes.csv')):
        e = by.setdefault(int(r['episode']), [0.0, 0, 0, 0])
        e[0] += float(r['mean_reward']) * int(r['steps'])
        e[1] += int(r['steps'])
        e[2] += int(r['dropped_packets'])
        e[3] += int(r['delivered_packets'])
    eps = sorted(by)
    return (np.array([by[e][0] / by[e][1] for e in eps]),          # mean reward per SBS per step (report Fig. 4.1)
            np.array([100 * by[e][2] / max(1, by[e][2] + by[e][3]) for e in eps]))


def slope_per_100(y):
    x = np.arange(len(y))
    return float(np.polyfit(x, y, 1)[0] * 100)


def select_setting(algo):
    rows = []
    for name, s in grid_runs[algo].items():
        rewards = [episode_table(r)[0] for r in s['runs']]
        w = CONVERGENCE['window']
        slopes = [slope_per_100(r[-w:]) for r in rewards]
        mean_slope = slope_per_100(np.mean([r[-w:] for r in rewards], axis=0))
        converged = all(abs(x) <= CONVERGENCE['max_slope_per_100'] for x in slopes + [mean_slope])
        val_reward, drops = [], {}
        for load in VALIDATION['loads']:
            rs, ds = [], []
            for run in s['runs']:
                r, d = episode_table(run.parent / 'validation' / f'{run.name}-l{load}')
                rs.append(r.mean())
                ds.append(d.mean())
            val_reward.append(np.mean(rs))
            drops[load] = float(np.mean(ds))
        feasible = all(d <= DROP_LIMIT for d in drops.values())
        rows.append(dict(name=name, hyper=s['hyper'], epsilon_horizon=s['horizon'], converged=converged,
                         slope_mean=mean_slope, slopes=slopes, feasible=feasible, drops=drops,
                         worst_drop=max(drops.values()), validation_reward=float(np.mean(val_reward))))
    pool = [r for r in rows if r['converged'] and r['feasible']] or [r for r in rows if r['feasible']]
    best = max(pool, key=lambda r: r['validation_reward']) if pool else min(rows, key=lambda r: r['worst_drop'])
    best['rule'] = ('converged and feasible' if best['converged'] and best['feasible']
                    else 'feasible (none converged)' if best['feasible'] else 'lowest worst drop (none feasible)')
    return best, rows


selection, lines = {}, []
for algo in GRID:
    best, rows = select_setting(algo)
    selection[algo] = best
    lines.append(f'== {algo}: chosen {best["name"]} ({best["rule"]})')
    for r in sorted(rows, key=lambda r: -r['validation_reward']):
        lines.append(f'  {r["name"]:45s} reward {r["validation_reward"]:7.1f}  worst drop {r["worst_drop"]:5.2f}%  '
                     f'slope {r["slope_mean"]:+6.1f}/100 ep  converged {r["converged"]!s:5s}  feasible {r["feasible"]}')
(GRID_DIR / 'selection.json').write_text(json.dumps(selection, indent=2, default=str))
(GRID_DIR / 'selection.txt').write_text('\n'.join(lines) + '\n')
say('phase 3 selection: ' + '; '.join(f'{a} {b["name"]} ({b["rule"]})' for a, b in selection.items()))

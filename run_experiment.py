"""Run the whole final experiment: training -> testing -> Always ACTIVE on the training episodes.

Methods (report Chapter 3): Federated DDQN, Independent DDQN, Federated PPO and Federated Tabular Q-learning,
each trained with 5 seeds, plus the Always ACTIVE baseline. Every method uses the same network, reward weights,
training length, training loads, FedAvg interval and seeds (fair comparison). The settings below are the final
settings of the report (they are also stored, with every default, in final-results/configs/).

Phases (finished runs are skipped and stopped trainings resume, so the script can simply be started again):
  1 training  4 methods x 5 seeds, 1,000 episodes each
  2 testing   every final model and Always ACTIVE on the 150 test seeds at load 0.3
  3 replay    Always ACTIVE on the training episodes of every seed (the baseline line of the training graphs)
Then: collect_results.py (one row per episode) and plots/ (the Chapter 4 graphs).

Usage: .venv/bin/python run_experiment.py --out results/final [--parallel 25] [--smoke]
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = str(HERE / '.venv/bin/python')


# =====================================================================================================================
# 1. Settings of the experiment
# =====================================================================================================================

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--out', type=Path, required=True, help='Results folder, e.g. results/final')
ap.add_argument('--parallel', type=int, default=25, help='Runs at the same time')
ap.add_argument('--smoke', action='store_true', help='Quick check of the chain: 5 episodes, 1 seed, 2 test seeds')
args = ap.parse_args()

EPISODES = 5 if args.smoke else 1000
SEEDS = [13] if args.smoke else [13, 10013, 20013, 30013, 40013]

# The same for every method: loads U(0.3, 2.0) per episode, 20-episode ACTIVE warm-up, FedAvg every 2,000 steps.
COMMON = ['--load-low', '0.3', '--load-high', '2.0', '--warmup-active-episodes', '20', '--explore-active-prob', '0.5',
          '--fedavg-interval', '2000', '--checkpoint-every', '50']

# Final hyperparameters of each algorithm: (epsilon horizon in steps, agent settings). The learning rate decays to
# 10% of its start value by the end of training for every algorithm (lr_final_fraction).
SETTINGS = {
    'ddqn': (40000, dict(learning_rate=5e-4, gamma=0.99, batch_size=64, replay_capacity=25000, target_sync=500,
                         n_step=16, loss='huber', hidden=[64, 64], lr_final_fraction=0.1)),
    'ppo': (40000, dict(learning_rate=1e-3, gamma=0.99, batch_size=64, rollout_length=500, epochs=4, hidden=[64, 64],
                        lr_final_fraction=0.1, value_norm=True, gae_lambda=0.95, target_kl=0, entropy_coef=0.01)),
    'qlearning': (10000, dict(learning_rate=0.02, gamma=0.99, alpha_power=0.7, q_init=40.0, n_step=8,
                              lr_final_fraction=0.1)),
}

# method: (algorithm, federated)
METHODS = {'fed-ddqn': ('ddqn', True), 'ind-ddqn': ('ddqn', False), 'fed-ppo': ('ppo', True),
           'fed-qlearning': ('qlearning', True)}

# Test: 150 unseen test seeds (simulator seed 91000 + k) at load 0.3.
TEST = dict(load='0.3', episodes=2 if args.smoke else 150, seed=91000)

OUT = args.out.resolve()
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'experiment.json').write_text(json.dumps(dict(settings=SETTINGS, methods=METHODS, seeds=SEEDS,
                                                     episodes=EPISODES, common=COMMON, test=TEST), indent=2))


# =====================================================================================================================
# 2. Running many runs in parallel (crash-safe)
# =====================================================================================================================

def say(msg):
    line = f'[{time.strftime("%m-%d %H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(OUT / 'experiment.log', 'a') as f:
        f.write(line + '\n')


def finished(folder):
    p = Path(folder) / 'summary.json'
    return p.exists() and json.loads(p.read_text()).get('status') == 'PASS'


def run_jobs(jobs, label):
    """jobs = [(command, output folder)]; runs the unfinished ones, args.parallel at a time."""
    todo = [(c, o) for c, o in jobs if not finished(o)]
    say(f'{label}: {len(jobs) - len(todo)} of {len(jobs)} already done, {len(todo)} to run')

    def one(job):
        cmd, out = job
        log = Path(str(out) + '.stdout')
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, 'a') as f:
            rc = subprocess.run([str(c) for c in cmd], cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc or not finished(out):
            say(f'{label}: FAILED {out.name} (exit {rc}, see {log.name})')

    with ThreadPoolExecutor(args.parallel) as pool:
        list(pool.map(one, todo))
    failed = [o.name for _, o in jobs if not finished(o)]
    if failed:
        say(f'{label}: STOPPED, {len(failed)} runs did not finish: {failed[:5]}')
        sys.exit(1)


def test_cmd(who, plan, out):
    return [PY, 'test.py', *who, *plan, '--output', out]


# =====================================================================================================================
# 3. Phase 1: training
# =====================================================================================================================

runs, jobs = {}, []
for method, (algo, federated) in METHODS.items():
    horizon, hyper = SETTINGS[algo]
    for s in SEEDS:
        out = OUT / 'training' / f'{method}-seed{s}'
        runs[(method, s)] = (algo, out)
        cmd = [PY, 'train.py', '--algo', algo, '--seed', s, '--episodes', EPISODES, *COMMON,
               '--epsilon-horizon', horizon, '--output', out, '--resume', '--no-transitions']
        if not federated:
            cmd.append('--independent')
        jobs.append((cmd + ['--hyper'] + [f'{k}={v}' for k, v in hyper.items()], out))
run_jobs(jobs, 'phase 1 training')


# =====================================================================================================================
# 4. Phase 2: testing (the same test episodes for every model and for Always ACTIVE)
# =====================================================================================================================

plan = ['--load', TEST['load'], '--episodes', TEST['episodes'], '--seed', TEST['seed']]
jobs = [(test_cmd(['--baseline'], plan, OUT / 'tests' / 'always-active'), OUT / 'tests' / 'always-active')]
for (method, s), (algo, run) in runs.items():
    sample = ['--sample-actions'] if algo == 'ppo' else []     # PPO acts by sampling its policy (report 3.5)
    out = OUT / 'tests' / f'{method}-seed{s}'
    jobs.append((test_cmd(['--models', run, *sample], plan, out), out))
run_jobs(jobs, 'phase 2 testing')


# =====================================================================================================================
# 5. Phase 3: Always ACTIVE on the training episodes (same seed = same episode loads for every method)
# =====================================================================================================================

jobs = []
for s in SEEDS:
    loads = {int(r['episode']): r['load'] for r in csv.DictReader(open(runs[('fed-ddqn', s)][1] / 'episodes.csv'))}
    trace = OUT / 'replay' / f'training-episodes-seed{s}.csv'
    trace.parent.mkdir(parents=True, exist_ok=True)
    with open(trace, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['slot', 'time', 'mean_load'] + [f'sbs{i}' for i in range(5)])
        for e in sorted(loads):
            w.writerow([e, f'training episode {e}', loads[e]] + [loads[e]] * 5)
    chunk = 100
    for a in range(0, len(loads), chunk):
        out = OUT / 'replay' / f'always-active-seed{s}-ep{a:04d}'
        jobs.append((test_cmd(['--baseline'], ['--trace', trace, '--trace-rows', f'{a}:{a + chunk}', '--seed', s + a],
                              out), out))
run_jobs(jobs, 'phase 3 replay')
say('ALL DONE')

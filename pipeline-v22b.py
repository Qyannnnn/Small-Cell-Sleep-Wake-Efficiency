"""Final experiment v22b (25 Nov 2026, user "go"): the v21 design on the 50-user network, as one crash-safe chain.

Design (the same for every agent):
  * network V22 (dfdrl/config.py): 1 MBS, 5 SBSs x 10 users, v21 reward (no QoS penalty);
  * training: 1,000 episodes, loads U(0.3, 2.0) (as v21; U(0.1, 1.0) made every PPO run collapse,
    results/grid-v22_20261124-1417), FedAvg every 2,000 steps, the same seeds;
  * hyperparameters = the choices of the v21 grid (8 settings x 3 seeds per agent, same rule for all;
    results/grid-v21q2-merged_20261119-1449/best.json; Q-learning = the v21q4 convergence retune);
  * learning-rate decay to 10% by episode 1,000 for every agent ([29] Razzac 2023), so training settles;
  * tested model = the model at the end of training; PPO acts by sampling its policy in tests (report 3.5.3).

Phases (finished runs are skipped, unfinished trainings resume, so the chain can simply be started again):
  1 final   5 methods x 5 seeds
  2 tests   every model and Always ACTIVE: 150 test seeds at loads 0.3 / 0.5 / 1.0 + the Milan week
  3 replay  Always ACTIVE on the training episodes of every seed (baseline line of the training graphs and the
            reward gain over Always ACTIVE used for the convergence check), in chunks of 100 episodes
Usage: .venv/bin/python pipeline-v22b.py --ts YYYYmmdd-HHMM [--parallel 25] [--smoke]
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

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--ts', required=True)
ap.add_argument('--parallel', type=int, default=25)
ap.add_argument('--smoke', action='store_true', help='Pipeline test: 5 episodes, 1 seed, 2 test episodes')
args = ap.parse_args()


# ---- the design ----

EPISODES = 5 if args.smoke else 1000
SEEDS = [13] if args.smoke else [13, 10013, 20013, 30013, 40013]
TRAIN = ['--load-low', '0.3', '--load-high', '2.0', '--warmup-active-episodes', '20', '--explore-active-prob', '0.5',
         '--fedavg-interval', '2000', '--checkpoint-every', '50']
DECAY = dict(lr_final_fraction=0.1)
SETTINGS = {   # algo: (epsilon horizon, agent hyperparameters) - v21 grid choices
    'ddqn': (40000, dict(learning_rate=5e-4, gamma=0.99, batch_size=64, replay_capacity=25000, target_sync=500,
                         n_step=16, loss='huber', hidden=[64, 64], **DECAY)),
    'ppo': (40000, dict(learning_rate=1e-3, gamma=0.99, batch_size=64, rollout_length=500, epochs=4,
                        entropy_coef=0.01, hidden=[64, 64], **DECAY)),
    'qlearning': (10000, dict(learning_rate=0.05, gamma=0.99, alpha_power=0.7, q_init=40.0, n_step=1, **DECAY)),
}
METHODS = {'fed-ddqn': ('ddqn', True), 'ind-ddqn': ('ddqn', False), 'fed-ppo': ('ppo', True),
           'ind-ppo': ('ppo', False), 'fed-qlearning': ('qlearning', True)}
TESTS = dict(loads=['0.3', '0.5', '1.0'], episodes=2 if args.smoke else 150, seed=91000,
             milan='traces/milan-week.csv', milan_rows='0:3' if args.smoke else '0:1008', milan_seed=95000)

tag = 'v22b-smoke' if args.smoke else 'v22b'
FINAL = HERE / 'results' / f'final-{tag}_{args.ts}'
PIPE = HERE / 'results' / f'pipeline-{tag}_{args.ts}'
for d in (FINAL, PIPE):
    d.mkdir(parents=True, exist_ok=True)


# ---- helpers ----

def say(msg):
    line = f'[{time.strftime("%m-%d %H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(PIPE / 'chain.log', 'a') as f:
        f.write(line + '\n')


def finished(folder):
    p = Path(folder) / 'summary.json'
    return p.exists() and json.loads(p.read_text()).get('status') == 'PASS'


def jobs_at_once():
    """How many jobs run at the same time: --parallel, unless a file PARALLEL in the pipeline folder says otherwise
    (lowered on 25 Nov night so the tests fit in memory next to the PPO-fix retraining). Speed only, never results."""
    f = PIPE / 'PARALLEL'
    return int(f.read_text()) if f.exists() else args.parallel


def run_jobs(jobs, label):
    todo = [(c, o) for c, o in jobs if not finished(o)]
    say(f'{label}: {len(jobs) - len(todo)} of {len(jobs)} already done, {len(todo)} to run')
    done = [0]

    def running(out):
        """A training / test already writing to this folder (e.g. restarted by hand): wait for it, never start a 2nd."""
        # '--' first: without it pgrep reads the pattern '--output ...' as an option and always answers "no"
        return subprocess.run(['pgrep', '-f', '--', f'--output {out}( |$)'], capture_output=True).returncode == 0

    def one(job):
        cmd, out = job
        log = Path(str(out) + '.stdout')
        log.parent.mkdir(parents=True, exist_ok=True)
        if running(out):
            say(f'{label}: {out.name} is already running, waiting for it')
            while running(out):
                time.sleep(60)
            rc = 0 if finished(out) else 1
        else:
            with open(log, 'a') as f:
                rc = subprocess.run([str(c) for c in cmd], cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode
        done[0] += 1
        if rc or not finished(out):
            say(f'{label}: FAILED {out.name} (exit {rc}, see {log.name})')
        elif done[0] % 10 == 0 or done[0] == len(todo):
            say(f'{label}: {done[0]}/{len(todo)} done')

    with ThreadPoolExecutor(jobs_at_once()) as pool:
        list(pool.map(one, todo))
    failed = [o.name for _, o in jobs if not finished(o)]
    if failed:
        say(f'{label}: STOPPED, {len(failed)} runs did not finish: {failed[:5]}')
        sys.exit(1)


(FINAL / 'experiment.json').write_text(json.dumps(dict(settings=SETTINGS, methods=METHODS, seeds=SEEDS,
                                                       episodes=EPISODES, train=TRAIN, tests=TESTS), indent=2))


# ---- phase 1: final training ----

runs, jobs = {}, []
for method, (algo, federated) in METHODS.items():
    horizon, hyper = SETTINGS[algo]
    for s in SEEDS:
        out = FINAL / 'training' / f'{method}-seed{s}'
        runs[(method, s)] = (algo, out)
        cmd = [PY, 'train.py', '--network', 'v22', '--algo', algo, '--seed', s, '--episodes', EPISODES, *TRAIN,
               '--epsilon-horizon', horizon, '--output', out, '--resume', '--no-transitions']
        if not federated:
            cmd.append('--independent')
        jobs.append((cmd + ['--hyper'] + [f'{k}={v}' for k, v in hyper.items()], out))
run_jobs(jobs, 'phase 1 final training')


# ---- phase 2: tests (identical test episodes for every model and for Always ACTIVE) ----

def evaluate(who, plan, out):
    return [PY, 'evaluate.py', '--network', 'v22', *who, *plan, '--output', out]


jobs = []
for load in TESTS['loads']:
    plan = ['--load', load, '--episodes', TESTS['episodes'], '--seed', TESTS['seed']]
    base = FINAL / 'tests' / f'load{load}'
    jobs.append((evaluate(['--baseline'], plan, base / 'always-active'), base / 'always-active'))
    for (method, s), (algo, run) in runs.items():
        sample = ['--sample-actions'] if algo == 'ppo' else []
        jobs.append((evaluate(['--models', run, *sample], plan, base / f'{method}-seed{s}'), base / f'{method}-seed{s}'))
# The Milan week (1,008 rows = 1,008 episodes, ~7.6 h as one job) runs in chunks of 126 rows, so the 26 long jobs
# spread evenly over the cores (26 Nov night; speed only). Row k keeps simulator seed milan_seed + k, exactly as in
# one job; chunk folders <name>-rows<first row> are merged by row ('slot') for the analysis.
first, last = (int(x) for x in TESTS['milan_rows'].split(':'))
chunk = 126
base = FINAL / 'tests' / 'milan'
who_list = [(['--baseline'], 'always-active')]
for (method, s), (algo, run) in runs.items():
    who_list.append((['--models', run] + (['--sample-actions'] if algo == 'ppo' else []), f'{method}-seed{s}'))
for who, name in who_list:
    for a in range(first, last, chunk):
        plan = ['--trace', TESTS['milan'], '--trace-rows', f'{a}:{min(a + chunk, last)}',
                '--seed', TESTS['milan_seed'] + a]
        jobs.append((evaluate(who, plan, base / f'{name}-rows{a:04d}'), base / f'{name}-rows{a:04d}'))
run_jobs(jobs, 'phase 2 tests')


# ---- phase 3: Always ACTIVE on the training episodes (same seed = same episode loads for every method) ----

jobs = []
for s in SEEDS:
    loads = {int(r['episode']): r['load'] for r in csv.DictReader(open(runs[('fed-ddqn', s)][1] / 'episodes.csv'))}
    trace = FINAL / 'replay' / f'training-episodes-seed{s}.csv'
    trace.parent.mkdir(parents=True, exist_ok=True)
    with open(trace, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['slot', 'time', 'mean_load'] + [f'sbs{i}' for i in range(5)])
        for e in sorted(loads):
            w.writerow([e, f'training episode {e}', loads[e]] + [loads[e]] * 5)
    chunk = 100
    for a in range(0, len(loads), chunk):
        out = FINAL / 'replay' / f'always-active-seed{s}-ep{a:04d}'
        plan = ['--trace', trace, '--trace-rows', f'{a}:{a + chunk}', '--seed', s + a]
        jobs.append((evaluate(['--baseline'], plan, out), out))
run_jobs(jobs, 'phase 3 replay')
say('ALL DONE')

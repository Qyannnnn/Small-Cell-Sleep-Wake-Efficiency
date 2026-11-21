#!/usr/bin/env python3
"""v21 chain (12 Nov 2026): the full run on the v21 network (supervisor meeting 10 Nov: realistic SINR, reward in real
units on a +-hundreds scale, equal tuning care for every agent).

What is new compared with v20:
  - network env 'v21' (users 10-50 m, 1x1 antennas, all indoor, MBS 43 dBm), so NOTHING from v19/v20 is reused:
    every agent, independent DDQN and always ACTIVE are trained / tested again
  - reward in real units (real_reward.py), agents learn from reward / 400
  - hyperparameters from the v21 grid (grid-v21-fair_...): 8 settings per agent x 3 seeds, the same budget for all
  - PPO is chosen and tested with SAMPLED actions only (its normal behaviour); its tests are named 'fed-ppo'
Kept from v20: 600 training episodes, a checkpoint every 50, FedAvg every 2000 steps for every federated agent, the
same start model for federated agents, n-step 16 for DDQN and Q-learning, PPO blocks of 500 steps, the v19 checkpoint
rule (drop <= 5% at validation loads 0.3/0.7/1.0, then highest validation reward), the v19 test seeds (150 per set),
the Milan week and the fixed loads 0.1-2.0 on the fresh seed 97000.

Phases (resumable: run the same command with the same --ts and finished work is skipped):
  0. wait for the v21 grid to finish (its best.json gives each agent's settings)
  1. training: 4 methods x 5 seeds at once; always ACTIVE tests (no training needed) on the spare cores
  2. checkpoint choice: greedy for DDQN / Q-learning / ind-DDQN, SAMPLED for PPO; always ACTIVE replay of the
     training episodes (for the training graphs) at the same time
  3. tests: 4 sets x 150 test seeds, the Milan week, the fixed loads, for every chosen model
  4. run-final-experiment.py (all tests done, so only verification, plots, tables) + test-set analysis

Usage: .venv/bin/python run-v21.py --grid results/grid-v21-fair_<time> [--parallel 24] [--ts <time of an earlier start>]"""
import argparse, json, os, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import envs

HERE = Path(__file__).resolve().parent
PY = str(HERE / '.venv/bin/python') if (HERE / '.venv/bin/python').exists() else sys.executable
R = HERE / 'results'


# ---- settings ----
# The v19 run supplies only the test design (test seeds, Milan days, loads); every model and baseline is new.
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--grid', type=Path, required=True, help='The v21 grid folder (grid-search.py --preset v21)')
ap.add_argument('--parallel', type=int, default=24, help='Simulations at once (24 cores)')
ap.add_argument('--ts', default=time.strftime('%Y%m%d-%H%M'), help='Start time used in every folder name (resume: the old one)')
ap.add_argument('--seeds', nargs='+', default=['13', '10013', '20013', '30013', '40013'])
ap.add_argument('--fedavg-interval', default='2000', help='Shared FedAvg interval (chosen in v20)')
ap.add_argument('--eval-seed', default='97000', help='Fresh simulator seed of the fixed-load tests (as v20)')
ap.add_argument('--grid-wait-hours', type=float, default=48, help='Give up if the grid is not done by then')
ap.add_argument('--episodes', default='600', help='Training episodes (v20: 600)')
ap.add_argument('--checkpoint-every', default='50')
ap.add_argument('--min-episode', default='200', help='First checkpoint considered by the checkpoint choice')
ap.add_argument('--smoke', action='store_true', help='Pipeline test only: 2 episodes per test set / Milan day, 1 per fixed load')
ap.add_argument('--q-n-step', default='16', help='Q-learning n-step (v21: 16; v21q1 rerun 15 Nov: 1 = one-step, see grid preset v21q1)')
# v21q2 (19 Nov 2026, user: "fix the others if needed"): stricter checkpoint choice, the SAME for every agent. Test drops
# ran above the 2-episode validation (PPO 4.9% at load 0.5, some models above 5%), so validation covers the whole
# test load range with 3x the episodes and keeps a 1-point margin under the 5% QoS limit. Defaults = the v21 rule.
ap.add_argument('--select-loads', nargs='+', default=['0.3', '0.7', '1.0'], help='Validation loads of the checkpoint choice')
ap.add_argument('--select-episodes', default='2', help='Validation episodes per load')
ap.add_argument('--drop-limit', default='5', help='Feasible = validation drop <= this %% at every load')
# v21q4 (21 Nov 2026, user: Q-learning must converge within the same 600 episodes). Only Q-learning is trained again
# (outside this chain, train-ddqn-mbs-experiment.py --q-alpha-power); every other agent, always ACTIVE and the training
# replay are linked from the earlier final run, so their models and test results stay exactly as they were.
ap.add_argument('--reuse-final', type=Path, help='Earlier final run whose results are linked for the methods not in --rerun')
ap.add_argument('--rerun', nargs='+', default=None, help='Methods chosen and tested again here (default: all)')
ap.add_argument('--name', default='v21', help='Folder names: pipeline-<name>, test-seeds-<name>, training-baseline-<name>')
ap.add_argument('--final-name', default='final-v21-sinr-reward', help='Folder name of the final run (before _<ts>)')
args = ap.parse_args()

ENV = 'v21'
COMMON = envs.ENVS[ENV]['args']
GRID = args.grid.resolve()
# The v19 folders (test seeds, loads, Milan days) were moved into previous-results on 20 Nov; read them from there.
OLD = R / 'previous-results_20261120-1732'
V19 = OLD / 'final-v19-fixed42_20261104-1215'
V19_TS = '20261104-1215'
TRACE = HERE / 'traces' / 'milan-week.csv'
EXP19 = json.loads((V19 / 'experiment.json').read_text())
METHODS = ['fed-ddqn', 'fed-ppo', 'fed-qlearning', 'ind-ddqn']
LOADS = EXP19['test_loads']

PIPE = R / f'pipeline-{args.name}_{args.ts}'
FINAL = R / f'{args.final_name}_{args.ts}'
REPLAY = R / f'training-baseline-{args.name}_{args.ts}'
SETS = {  # name -> (v21 folder, low, high, v19 folder with the same test seeds)
    'random': (R / f'test-seeds-{args.name}_{args.ts}', '0.1', '1.0', OLD / f'test-seeds-v19_{V19_TS}'),
    'load0.3': (R / f'test-seeds-{args.name}-load0.3_{args.ts}', '0.3', '0.3', OLD / f'test-seeds-v19-load0.3_{V19_TS}'),
    'load0.5': (R / f'test-seeds-{args.name}-load0.5_{args.ts}', '0.5', '0.5', OLD / f'test-seeds-v19-load0.5_{V19_TS}'),
    'load1.0': (R / f'test-seeds-{args.name}-load1.0_{args.ts}', '1.0', '1.0', OLD / f'test-seeds-v19-load1.0_{V19_TS}')}
RERUN = args.rerun or METHODS

# Given to the training and to run-final-experiment.py. The grid's best.json already carries n-step 16, PPO blocks of
# 500 and the same start model; the overrides below only make sure of it.
V21 = ['--env', ENV, '--grid-dir', str(GRID), '--episodes', args.episodes, '--checkpoint-every', args.checkpoint_every,
       '--q-n-step', args.q_n_step, '--ppo-rollout-override', '500', '--fed-same-init']

PIPE.mkdir(parents=True, exist_ok=True)
log = open(PIPE / 'chain.log', 'a')


# ---- helpers ----
def say(msg):
    line = f'[{time.strftime("%m-%d %H:%M:%S")}] {msg}'
    print(line, flush=True)
    log.write(line + '\n')
    log.flush()


def sh(cmd, logfile):
    with open(logfile, 'a') as f:
        return subprocess.run([str(c) for c in cmd], cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode


def finished(d):
    p = Path(d) / 'summary.json'
    return p.exists() and json.loads(p.read_text()).get('status') == 'PASS'


def stop(msg):
    say(f'STOPPED: {msg}')
    sys.exit(1)


def link(src, dst):
    if not dst.exists() and not dst.is_symlink():
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(src, dst)


(PIPE / 'chain.json').write_text(json.dumps(dict(vars(args), grid=str(GRID), final=str(FINAL), replay=str(REPLAY),
                                                 sets={k: str(v[0]) for k, v in SETS.items()}, v21_flags=V21), indent=2, default=str))
say(f'v21 chain start: grid {GRID.name}, final {FINAL.name}, {args.parallel} at a time')


# ---- 0. wait for the grid ----
# The grid writes best.json at the end of its ranking and prints GRID DONE; until then nothing can start.
def grid_done():
    out = GRID / 'grid.stdout'
    return (GRID / 'best.json').exists() and out.exists() and 'GRID DONE' in out.read_text()


t0 = time.time()
if not grid_done():
    say('phase 0: waiting for the grid')
while not grid_done():
    if time.time() - t0 > args.grid_wait_hours * 3600:
        stop(f'grid not done after {args.grid_wait_hours} h')
    time.sleep(300)
BEST = json.loads((GRID / 'best.json').read_text())['best']
say('phase 0 done: grid choice ' + ', '.join(f'{a} {b["name"]} (feasible {b["feasible"]})' for a, b in BEST.items()))


# ---- tests (used in phases 1 and 3) ----
# Folder names are exactly those of run-final-experiment.py and run-test-seeds.py, so their analysis finds them.
# PPO models are tested with sampled actions (--sample-actions) under the plain name fed-ppo.
def model_dir(m, s):
    return FINAL / 'selected' / f'{m}-seed{s}'


def prepare_sets():
    for d, *_, old in SETS.values():
        for sub in ('evaluation', 'csv', 'graphs'):
            (d / sub).mkdir(parents=True, exist_ok=True)
        if not (d / 'test-set.csv').exists():
            lines = (old / 'test-set.csv').read_text().splitlines(keepends=True)
            (d / 'test-set.csv').write_text(''.join(lines[:3] if args.smoke else lines))  # smoke: header + 2 seeds


def test_jobs(cmd, extra, tag):
    """Every test of one model (cmd = evaluate-ddqn.py ... or the always-ACTIVE runner): sets, Milan, fixed loads."""
    base = str(json.loads((SETS['random'][3] / 'evaluation' / 'always-active' / 'config.json').read_text())['seed'])
    jobs = []
    for d, *_ in SETS.values():
        jobs.append(([*cmd, '--trace', d / 'test-set.csv', '--seed', base, '--load', '1', *extra], d / 'evaluation' / tag, 150))
    for day, rows_ in EXP19['trace_days']:
        if args.smoke:
            rows_ = f'{rows_.split(":")[0]}:{int(rows_.split(":")[0]) + 2}'
        jobs.append(([*cmd, '--trace', TRACE, '--trace-rows', rows_, '--seed', EXP19['trace_seed'], '--load', '1', *extra],
                     FINAL / 'evaluation' / f'{tag}-lmilan-{day}', 144))
    for load in LOADS:
        jobs.append(([*cmd, '--episodes', '1' if args.smoke else EXP19['eval_episodes'], '--load', load, '--seed', args.eval_seed, *extra],
                     FINAL / 'evaluation' / f'{tag}-l{load}', 3))
    return jobs


def jobs_now(models=True):
    """Every unfinished test job (longest first): always ACTIVE, plus every chosen model when models=True."""
    jobs = test_jobs([PY, 'run-all-active-baseline.py', *COMMON, '--fixed-action', '0'], [], 'always-active')
    for m in (METHODS if models else []):
        for s in args.seeds:
            ck = model_dir(m, s)
            if finished(ck):
                extra = ['--sample-actions'] if m == 'fed-ppo' else []
                jobs += test_jobs([PY, 'evaluate-ddqn.py', *COMMON, '--checkpoint-dir', ck], extra, f'{m}-seed{s}')
    return sorted([j for j in jobs if not finished(j[1])], key=lambda j: -j[2])


def run_job(job):
    cmd, out, _ = job
    if finished(out):
        return None
    if out.exists() or out.is_symlink():  # an unfinished earlier attempt is kept as evidence and run again
        dst = PIPE / 'incomplete' / f'{out.parent.parent.name}__{out.name}_{time.strftime("%Y%m%d-%H%M%S")}'
        dst.parent.mkdir(exist_ok=True)
        shutil.move(str(out), str(dst))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out) + '.stdout', 'w') as f:
        rc = subprocess.run([str(c) for c in cmd] + ['--max-wall-seconds', '86400', '--output', str(out)],
                            cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode
    return f'{out.parent.parent.name}/{out.name} exit={rc}' if rc else None


def run_jobs(parallel, label, models=True):
    jobs = jobs_now(models)
    say(f'{label}: {len(jobs)} test jobs, {parallel} at a time')
    with ThreadPoolExecutor(parallel) as pool:
        for i, f in enumerate(as_completed([pool.submit(run_job, j) for j in jobs]), 1):
            if f.result():
                say(f.result())
            if i % 25 == 0:
                say(f'{label}: {i}/{len(jobs)} done')


# ---- 1. training (+ always ACTIVE tests on the spare cores) ----
TRAIN_CMD = [PY, 'run-final-experiment.py', '--train-only', *V21, '--methods', *METHODS, '--seeds', *args.seeds,
             '--fedavg-interval', args.fedavg_interval, '--parallel', str(len(METHODS) * len(args.seeds)), '--output', FINAL]
train_rc = {}


def final_train():
    for attempt in (1, 2):  # a second attempt resumes runs cut short (resume.pt)
        train_rc[attempt] = sh(TRAIN_CMD, PIPE / 'final-training.stdout')
        if all(finished(FINAL / 'training' / f'{m}-seed{s}') for m in METHODS for s in args.seeds):
            return


prepare_sets()


# ---- v21q4: link the earlier run's results for the methods not run again ----
# Training, chosen model and every test of those methods (and of always ACTIVE) point at the earlier final run, so the
# phases below find them finished and only --rerun methods are chosen and tested. The training replay depends only on
# the seed (every method with one seed has the same episode loads), so it is linked as a whole.
def reuse_earlier(old_final):
    old_ts = old_final.name.rsplit('_', 1)[1]
    old_pipe = json.loads((R / f'pipeline-v21_{old_ts}' / 'chain.json').read_text())
    keep = [m for m in METHODS if m not in RERUN]
    for m in keep:
        for s in args.seeds:
            link(old_final / 'training' / f'{m}-seed{s}', FINAL / 'training' / f'{m}-seed{s}')
            link((old_final / 'selected' / f'{m}-seed{s}').resolve(), model_dir(m, s))
    for tag in ['always-active'] + [f'{m}-seed{s}' for m in keep for s in args.seeds]:
        for p in (old_final / 'evaluation').glob(f'{tag}-l*'):
            link(p, FINAL / 'evaluation' / p.name)
        for name, (d, *_) in SETS.items():
            old_set = Path(old_pipe['sets'][name])
            for p in (old_set / 'evaluation' / tag, old_set / 'evaluation' / f'{tag}.stdout'):
                if p.exists():
                    link(p, d / 'evaluation' / p.name)
    link(Path(old_pipe['replay']), REPLAY)
    shutil.copy2(old_final / 'checkpoint_selection.txt', FINAL / f'checkpoint_selection_{old_final.name}.txt')
    say(f'reused from {old_final.name}: {", ".join(keep)}, always ACTIVE, training replay; run again: {", ".join(RERUN)}')


if args.reuse_final:
    reuse_earlier(args.reuse_final.resolve())
    # The rerun methods were trained outside this chain (their own settings), so the chain never trains them itself.
    if not all(finished(FINAL / 'training' / f'{m}-seed{s}') for m in METHODS for s in args.seeds):
        stop('--reuse-final: training of a rerun method is unfinished; it is trained outside this chain')

if not all(finished(FINAL / 'training' / f'{m}-seed{s}') for m in METHODS for s in args.seeds):
    say(f'phase 1: training {len(METHODS)} methods x {len(args.seeds)} seeds; always ACTIVE tests alongside')
    trainer = threading.Thread(target=final_train)
    trainer.start()
    run_jobs(max(2, args.parallel - len(METHODS) * len(args.seeds)), 'always ACTIVE tests', models=False)
    trainer.join()
    if not all(finished(FINAL / 'training' / f'{m}-seed{s}') for m in METHODS for s in args.seeds):
        stop(f'training unfinished (exit codes {train_rc})')
say('phase 1 done')


# ---- 2. checkpoint choice (+ always ACTIVE replay of the training episodes) ----
# Greedy for DDQN, Q-learning and independent DDQN; PPO with sampled actions into ppo-sampled/, linked as its choice.
def select_all(parallel):
    common = ['--final-dir', FINAL, '--env', ENV, '--parallel', parallel, '--min-episode', args.min_episode,
              '--loads', *args.select_loads, '--drop-limit', args.drop_limit,
              '--episodes', '1' if args.smoke else args.select_episodes]
    # v21q4: with --rerun, only those methods are validated (select-checkpoint.py --only takes one name prefix).
    greedy = [m for m in RERUN if m != 'fed-ppo']
    if greedy == METHODS[:1] + METHODS[2:]:
        sh([PY, 'select-checkpoint.py', *common, '--skip', 'fed-ppo'], PIPE / 'selection.stdout')
    else:
        for m in greedy:
            sh([PY, 'select-checkpoint.py', *common, '--only', m], PIPE / 'selection.stdout')
    if 'fed-ppo' in RERUN:
        sh([PY, 'select-checkpoint.py', *common, '--sample-actions', '--only', 'fed-ppo', '--out', FINAL / 'ppo-sampled'],
           PIPE / 'selection-ppo-sampled.stdout')
    for s in args.seeds:
        src = FINAL / 'ppo-sampled' / 'selected' / f'fed-ppo-seed{s}'
        if finished(src):
            link(src, model_dir('fed-ppo', s))


def replay():
    # Same episodes as training (seed s+e, the logged per-SBS loads) with every SBS always ACTIVE.
    if not (REPLAY / 'check.txt').exists():
        sh([PY, 'run-training-baseline.py', '--final-dir', FINAL, '--env', ENV, '--parallel', '5', '--output', REPLAY],
           PIPE / 'training-baseline.stdout')


# Only the checkpoint choice gates the tests. The replay is just for the training graphs: once the choice is done, a
# missing or cut-short replay is rerun separately (watchdog), never again here, so the tests don't wait ~3 h for it
# and two replays never write the same folder (14 Nov).
missing = [f'{m}-seed{s}' for m in METHODS for s in args.seeds if not finished(model_dir(m, s))]
if missing:
    say('phase 2: checkpoint choice (PPO sampled) + always ACTIVE replay of the training episodes')
    rep = threading.Thread(target=replay)
    rep.start()
    select_all(str(max(2, args.parallel - 5)))
    rep.join()
missing = [f'{m}-seed{s}' for m in METHODS for s in args.seeds if not finished(model_dir(m, s))]
if missing:
    stop(f'checkpoint choice missing for {missing}')
say('phase 2 done' + ('' if (REPLAY / 'check.txt').exists() else ' (always ACTIVE replay unfinished, see training-baseline.stdout)'))


# ---- 3. tests ----
run_jobs(args.parallel, 'phase 3 tests')
if jobs_now():
    run_jobs(args.parallel, 'phase 3 retry')
    if jobs_now():
        stop(f'{len(jobs_now())} test jobs unfinished')
say('phase 3 done')


# ---- 4. verification, plots, tables, test-set analysis ----
# run-final-experiment.py finds every test finished and only runs its verification, plot-results.py and the tables.
rc = sh([PY, 'run-final-experiment.py', *V21, '--methods', *METHODS, '--seeds', *args.seeds, '--fedavg-interval', args.fedavg_interval,
         '--models', 'selected', '--trace', TRACE, '--eval-seed', args.eval_seed, '--parallel', str(args.parallel), '--output', FINAL],
        PIPE / 'final-analysis.stdout')
say(f'phase 4: run-final-experiment analysis exit {rc}')
for name, (d, lo, hi, _) in SETS.items():
    rc = sh([PY, 'run-test-seeds.py', '--env', ENV, '--final-dir', FINAL, '--models', FINAL / 'selected', '--n', '2' if args.smoke else '150', '--low', lo,
             '--high', hi, '--output', d, '--plots-only'], d / 'analysis.stdout')
    say(f'test set {name}: analysis exit {rc}')
say('V21 DONE')

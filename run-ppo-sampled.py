#!/usr/bin/env python3
"""v19 PPO with SAMPLED actions (8 Nov 2026): choose the checkpoints again and rerun every PPO test.

Why: the v19 PPO models failed QoS when tested greedily (argmax), but passed validation when their actions were
sampled from the policy, as in training (results/check-v19-ppo-sampled_20261108-1301). This repeats the whole
PPO test chain with sampled actions so both versions can be reported side by side. Nothing in --final-dir changes.

Phases (all resumable: a finished job, summary.json PASS, is skipped when the same command is run again):
  1. checkpoint selection, PPO only, sampled (select-checkpoint.py --sample-actions --only fed-ppo --out <OUT>)
  2. the 4 sets of 150 test seeds (same test-set.csv as the greedy sets; Always ACTIVE linked from them, not rerun)
     + the fixed loads 0.1-2.0 and the Milan week (same settings as run-final-experiment.py)
     -> one pool of --parallel jobs, longest (Milan) first
  3. analysis: run-test-seeds.py --plots-only for each set (summary.txt, csv, graphs)
Usage: .venv/bin/python run-ppo-sampled.py --final-dir results/final-v19-fixed42_20261104-1215 --output results/ppo-sampled-v19_<time>"""
import argparse, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import envs

HERE = Path(__file__).resolve().parent
PY = str(HERE / '.venv/bin/python') if (HERE / '.venv/bin/python').exists() else sys.executable
ap = argparse.ArgumentParser()
ap.add_argument('--final-dir', type=Path, required=True)
ap.add_argument('--output', type=Path, required=True)
ap.add_argument('--env', default='v19')
ap.add_argument('--parallel', type=int, default=16)
args = ap.parse_args()
FIN, OUT = args.final_dir.resolve(), args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
COMMON = envs.ENVS[args.env]['args']
EXP = json.loads((FIN / 'experiment.json').read_text())
SEEDS = ['13', '10013', '20013', '30013', '40013']
TS = FIN.name.split('_')[1]
GREEDY_SETS = {'random': f'test-seeds-v19_{TS}', 'load0.3': f'test-seeds-v19-load0.3_{TS}',
               'load0.5': f'test-seeds-v19-load0.5_{TS}', 'load1.0': f'test-seeds-v19-load1.0_{TS}'}
SET_LOADS = {'random': ('0.1', '1.0'), 'load0.3': ('0.3', '0.3'), 'load0.5': ('0.5', '0.5'), 'load1.0': ('1.0', '1.0')}
log = open(OUT / 'pipeline.log', 'a')


def say(msg):
    line = f'[{time.strftime("%m-%d %H:%M:%S")}] {msg}'
    print(line, flush=True)
    log.write(line + '\n')
    log.flush()


def finished(d):
    p = d / 'summary.json'
    return p.exists() and json.loads(p.read_text()).get('status') == 'PASS'


def run(cmd, out):
    """Run one evaluate-ddqn.py job unless finished; an unfinished folder is moved to incomplete/ first."""
    if finished(out):
        return None
    if out.exists():
        dst = OUT / 'incomplete' / f'{out.name}_{time.strftime("%Y%m%d-%H%M%S")}'
        dst.parent.mkdir(exist_ok=True)
        shutil.move(str(out), str(dst))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out) + '.stdout', 'w') as f:
        rc = subprocess.run(cmd + ['--sample-actions', '--max-wall-seconds', '86400', '--output', str(out)],
                            cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode
    return f'{out.relative_to(OUT)} exit={rc}'


# ---- phase 1: choose the PPO checkpoints again, with sampled actions ----
say(f'phase 1: PPO checkpoint selection with sampled actions -> {OUT}')
rc = subprocess.run([PY, 'select-checkpoint.py', '--final-dir', str(FIN), '--env', args.env, '--parallel', str(args.parallel),
                     '--sample-actions', '--only', 'fed-ppo', '--out', str(OUT)], cwd=HERE,
                    stdout=open(OUT / 'selection.stdout', 'a'), stderr=subprocess.STDOUT).returncode
sel = {s: OUT / 'selected' / f'fed-ppo-seed{s}' for s in SEEDS}
if rc or not all(finished(d) for d in sel.values()):
    say(f'phase 1 FAILED (exit {rc}); stop')
    sys.exit(1)
say('phase 1 done: ' + ', '.join(f"seed {s} ep {json.loads((d / 'summary.json').read_text())['chosen_episode']}" for s, d in sel.items()))


# ---- phase 2a: the 4 test-seed sets (identical test seeds; Always ACTIVE linked from the greedy set) ----
jobs = []
for name, greedy in GREEDY_SETS.items():
    tdir = OUT / f'test-seeds-{name}'
    (tdir / 'evaluation').mkdir(parents=True, exist_ok=True)
    (tdir / 'csv').mkdir(exist_ok=True)
    (tdir / 'graphs').mkdir(exist_ok=True)
    shutil.copy2(HERE / 'results' / greedy / 'test-set.csv', tdir / 'test-set.csv')
    aa = tdir / 'evaluation' / 'always-active'
    if not aa.exists():
        os.symlink(HERE / 'results' / greedy / 'evaluation' / 'always-active', aa)
    base = json.loads(open(HERE / 'results' / greedy / 'evaluation' / 'always-active' / 'config.json').read())['seed']
    for s in SEEDS:
        jobs.append(([PY, 'evaluate-ddqn.py', *COMMON, '--checkpoint-dir', str(sel[s]), '--trace', str(tdir / 'test-set.csv'),
                      '--seed', str(base), '--load', '1'], tdir / 'evaluation' / f'fed-ppo-seed{s}', 150))


# ---- phase 2b: fixed loads 0.1-2.0 and the Milan week (same settings as run-final-experiment.py) ----
for s in SEEDS:
    ck = ['--checkpoint-dir', str(sel[s])]
    for day, rows in EXP['trace_days']:
        jobs.append(([PY, 'evaluate-ddqn.py', *COMMON, *ck, '--trace', str((HERE / EXP['trace']).resolve()), '--trace-rows', rows,
                      '--seed', EXP['trace_seed'], '--load', '1'], OUT / 'evaluation' / f'fed-ppo-seed{s}-lmilan-{day}', 144))
    for load in EXP['test_loads']:
        jobs.append(([PY, 'evaluate-ddqn.py', *COMMON, *ck, '--episodes', EXP['eval_episodes'], '--load', load,
                      '--seed', EXP['eval_seed']], OUT / 'evaluation' / f'fed-ppo-seed{s}-l{load}', int(EXP['eval_episodes'])))

jobs.sort(key=lambda j: -j[2])  # longest first: test sets (150 episodes), Milan days (144), fixed loads (3)
say(f'phase 2: {len(jobs)} evaluation jobs, {args.parallel} at a time')
with ThreadPoolExecutor(args.parallel) as pool:
    for i, f in enumerate(as_completed([pool.submit(run, cmd, out) for cmd, out, _ in jobs]), 1):
        msg = f.result()
        if msg:
            say(f'{i}/{len(jobs)} {msg}')
bad = [str(out.relative_to(OUT)) for _, out, _ in jobs if not finished(out)]
if bad:
    say(f'phase 2 unfinished: {bad}; run the same command again to continue')
    sys.exit(1)


# ---- phase 3: analysis of each test set (summary.txt, csv, graphs) ----
for name in GREEDY_SETS:
    lo, hi = SET_LOADS[name]
    subprocess.run([PY, 'run-test-seeds.py', '--env', args.env, '--final-dir', str(FIN), '--models', str(OUT / 'selected'),
                    '--n', '150', '--low', lo, '--high', hi, '--output', str(OUT / f'test-seeds-{name}'), '--plots-only'],
                   cwd=HERE, stdout=open(OUT / f'test-seeds-{name}' / 'analysis.stdout', 'w'), stderr=subprocess.STDOUT)
say('PPO SAMPLED DONE')

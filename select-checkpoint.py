#!/usr/bin/env python3
"""v19 model selection: choose which saved checkpoint of every training run is tested.

Every training run keeps a model every 50 episodes (agent-<i>-ep0050.pt ... ep0600.pt). Each checkpoint from
--min-episode on is run greedily (no exploration, no learning) on the VALIDATION seed 90000 at loads 0.3, 0.7 and 1.0
(2 episodes each). The test seeds are never used here.

Rule (user decision, 4 Nov 2026), the same for every agent:
  feasible = packet drop <= 5% at every validation load;
  chosen   = the feasible checkpoint with the highest validation reward (the training reward weights);
  if no checkpoint is feasible, the one with the lowest worst-load drop is chosen and this is written down.

Usage:
  .venv/bin/python select-checkpoint.py --final-dir results/final-v19-<label>_<time> --env v19 [--parallel 24]
Output (inside --final-dir):
  validation/<run>/ep<NNNN>/l<load>/   evaluation of every checkpoint (resumable: finished ones are skipped)
  selected/<run>/agent-<i>.pt          the chosen models, + summary.json (status PASS, chosen episode, rule)
  csv/checkpoint_validation.csv        one row per run and checkpoint
  checkpoint_selection.txt             the table and the choice for every run
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import envs

HERE = Path(__file__).resolve().parent
PY = str(HERE / '.venv/bin/python') if (HERE / '.venv/bin/python').exists() else sys.executable


# ---- arguments ----
# The validation set-up is fixed by the plan (seed 90000; loads 0.3 / 0.7 / 1.0; 2 episodes); the options exist
# only so the run is documented and reproducible. --min-episode skips the early, still-exploring checkpoints.
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--final-dir', type=Path, required=True)
ap.add_argument('--env', default='v19', choices=list(envs.ENVS))
ap.add_argument('--loads', nargs='+', default=['0.3', '0.7', '1.0'])
ap.add_argument('--episodes', default='2')
ap.add_argument('--seed', default='90000')
ap.add_argument('--min-episode', type=int, default=200)
ap.add_argument('--drop-limit', type=float, default=5.0, help='QoS limit on the drop at every validation load (%%)')
ap.add_argument('--parallel', type=int, default=24)

# PPO sampled-action check (8 Nov): select again with sampled PPO actions, only some runs, into a separate folder
# so the original (greedy) selection in --final-dir is never overwritten.
ap.add_argument('--sample-actions', action='store_true', help='PPO only: sample actions instead of argmax (evaluate-ddqn.py)')
ap.add_argument('--only', default='', help='Only runs whose name starts with this, e.g. fed-ppo')
ap.add_argument('--skip', default='', help='v21: leave out runs whose name starts with this (PPO is chosen separately, sampled)')
ap.add_argument('--out', type=Path, help='Folder for validation/, selected/, csv/ and the tables (default: --final-dir)')
args = ap.parse_args()

FIN = args.final_dir.resolve()
OUT = (args.out or args.final_dir).resolve()
OUT.mkdir(parents=True, exist_ok=True)
COMMON = envs.ENVS[args.env]['args']
VAL = OUT / 'validation'
SEL = OUT / 'selected'
log = open(OUT / 'checkpoint_selection.log', 'a')


def say(msg):
    line = f'[{time.strftime("%m-%d %H:%M:%S")}] {msg}'
    print(line, flush=True)
    log.write(line + '\n')
    log.flush()


def finished(d):
    p = d / 'summary.json'
    return p.exists() and json.loads(p.read_text()).get('status') == 'PASS'


# ---- 1. find the runs and their checkpoints ----
# A run = one training folder with summary.json PASS. Its checkpoints are the agent-0-ep<NNNN>.pt files;
# each checkpoint gets a folder validation/<run>/ep<NNNN>/models/ with agent-<i>.pt links (what evaluate-ddqn.py reads).
runs = [p for p in sorted((FIN / 'training').glob('*-seed*')) if p.is_dir() and finished(p) and p.name.startswith(args.only)
        and not (args.skip and p.name.startswith(args.skip))]
checkpoints = {}  # run name -> list of episodes
for run in runs:
    eps = sorted(int(m.group(1)) for f in run.glob('agent-0-ep*.pt') for m in [re.match(r'agent-0-ep(\d+)\.pt$', f.name)] if m)
    checkpoints[run.name] = [e for e in eps if e >= args.min_episode]
    n_agents = len(list(run.glob('agent-*-ep' + f'{eps[0]:04d}' + '.pt'))) if eps else 0
    for e in checkpoints[run.name]:
        models = VAL / run.name / f'ep{e:04d}' / 'models'
        models.mkdir(parents=True, exist_ok=True)
        for i in range(n_agents):
            link = models / f'agent-{i}.pt'
            if not link.exists():
                os.symlink(run / f'agent-{i}-ep{e:04d}.pt', link)
say(f'{len(runs)} runs, {sum(map(len, checkpoints.values()))} checkpoints from episode {args.min_episode}, '
    f'validation seed {args.seed}, loads {args.loads}, {args.episodes} episodes each')


# ---- 2. run the validation episodes ----
# One evaluate-ddqn.py job per (run, checkpoint, load). Finished jobs are skipped, so after a crash or restart the
# same command simply continues; an unfinished job folder is moved to validation/incomplete/ and run again.
def validate(job):
    run, e, load = job
    out = VAL / run / f'ep{e:04d}' / f'l{load}'
    if finished(out):
        return None
    if out.exists():
        dst = VAL / 'incomplete' / f'{run}__ep{e:04d}__l{load}_{time.strftime("%Y%m%d-%H%M%S")}'
        dst.parent.mkdir(exist_ok=True)
        shutil.move(str(out), str(dst))
    cmd = [PY, 'evaluate-ddqn.py', *COMMON, '--checkpoint-dir', str(VAL / run / f'ep{e:04d}' / 'models'),
           '--episodes', args.episodes, '--load', load, '--seed', args.seed, '--max-wall-seconds', '86400', '--output', str(out)]
    if args.sample_actions:
        cmd.append('--sample-actions')
    with open(str(out) + '.stdout', 'w') as f:
        rc = subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode
    return f'{run} ep{e} load {load} exit={rc}' if rc else None


jobs = [(run, e, load) for run, eps in checkpoints.items() for e in eps for load in args.loads]
with ThreadPoolExecutor(args.parallel) as pool:
    for i, f in enumerate(as_completed([pool.submit(validate, j) for j in jobs]), 1):
        if f.result():
            say(f.result())
        if i % 50 == 0:
            say(f'{i} of {len(jobs)} validation jobs done')


# ---- 3. score every checkpoint ----
# Per load: drop = dropped / (delivered + dropped) over all SBSs and episodes; reward = mean reward per SBS per step.
# Checkpoint reward = mean over the loads; worst drop = the highest of the per-load drops.
def score(d):
    rows = list(csv.DictReader(open(d / 'episodes.csv')))
    delivered = sum(float(r['delivered_packets']) for r in rows)
    dropped = sum(float(r['dropped_packets']) for r in rows)
    reward = sum(float(r['mean_reward']) for r in rows) / len(rows)
    return 100 * dropped / max(1, delivered + dropped), reward


table = []
for run, eps in checkpoints.items():
    for e in eps:
        dirs = [VAL / run / f'ep{e:04d}' / f'l{load}' for load in args.loads]
        if not all(finished(d) for d in dirs):
            continue
        per_load = [score(d) for d in dirs]
        row = dict(run=run, episode=e, reward=sum(r for _, r in per_load) / len(per_load),
                   worst_drop_pct=max(dr for dr, _ in per_load))
        for load, (dr, rw) in zip(args.loads, per_load):
            row[f'drop_pct_l{load}'] = dr
            row[f'reward_l{load}'] = rw
        row['feasible'] = row['worst_drop_pct'] <= args.drop_limit
        table.append(row)

(OUT / 'csv').mkdir(exist_ok=True)
with open(OUT / 'csv' / 'checkpoint_validation.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)


# ---- 4. choose and copy the tested model of every run ----
# Highest reward among feasible checkpoints; if none is feasible, the lowest worst-load drop. The chosen
# agent-<i>-ep<NNNN>.pt files are copied to selected/<run>/agent-<i>.pt with a summary.json that says why.
txt = [f'Checkpoint selection: validation seed {args.seed}, loads {", ".join(args.loads)}, {args.episodes} episodes each; '
       f'checkpoints from episode {args.min_episode}.' + (' PPO actions SAMPLED (not argmax).' if args.sample_actions else ''),
       f'Rule: feasible = drop <= {args.drop_limit:g}% at every load; chosen = highest validation reward among feasible '
       f'(else lowest worst-load drop).', '']
for run in checkpoints:
    mine = [r for r in table if r['run'] == run]
    if not mine:
        txt.append(f'{run}: no finished validation, nothing selected')
        continue
    feasible = [r for r in mine if r['feasible']]
    pick = max(feasible, key=lambda r: r['reward']) if feasible else min(mine, key=lambda r: r['worst_drop_pct'])
    why = 'highest validation reward among feasible' if feasible else 'no feasible checkpoint: lowest worst-load drop'

    txt.append(f'== {run}')
    txt.append(f"{'episode':>8s}{'reward':>9s}" + ''.join(f'{"drop " + l:>11s}' for l in args.loads) + f"{'ok':>5s}")
    for r in mine:
        mark = '  <- chosen' if r is pick else ''
        txt.append(f"{r['episode']:8d}{r['reward']:9.3f}" + ''.join(f"{r[f'drop_pct_l{l}']:10.2f}%" for l in args.loads)
                   + f"{'yes' if r['feasible'] else 'no':>5s}{mark}")
    txt.append(f"chosen: episode {pick['episode']} ({why})")
    txt.append('')

    dst = SEL / run
    dst.mkdir(parents=True, exist_ok=True)
    for src in sorted((FIN / 'training' / run).glob(f"agent-*-ep{pick['episode']:04d}.pt")):
        shutil.copy2(src, dst / src.name.replace(f"-ep{pick['episode']:04d}", ''))
    (dst / 'summary.json').write_text(json.dumps(dict(status='PASS', chosen_episode=pick['episode'], rule=why,
                                                      validation_seed=args.seed, loads=args.loads, drop_limit_pct=args.drop_limit,
                                                      sample_actions=args.sample_actions, chosen=pick, candidates=mine), indent=2))

(OUT / 'checkpoint_selection.txt').write_text('\n'.join(txt) + '\n')
print('\n'.join(txt))
say(f'SELECTION DONE: {len(list(SEL.glob("*-seed*")))} runs -> {SEL}')

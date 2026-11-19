#!/usr/bin/env python3
"""v21q1 (15 Nov 2026): set up the v21 rerun in which ONLY Q-learning is new (one-step updates, grid preset v21q1).

Everything else is taken from the finished v21 run (--old-ts) without running it again:
  - a merged grid folder: DDQN / PPO settings from the v21 grid, Q-learning settings from the v21q1 grid
  - the new final folder and the four test-set folders get the finished DDQN / PPO / independent DDQN / always ACTIVE
    trainings, validations and tests as HARD LINKS (finished runs are only read, never written again)
  - chosen models (selected/) are REAL copies, because select-checkpoint.py writes them again (a hard link would
    change the old run's files); PPO's choice is linked again by run-v21.py from the new ppo-sampled/
  - the always ACTIVE replay of the training episodes is a symlink to the old one (it is complete, check.txt)
Nothing of the old fed-qlearning is copied: run-v21.py --ts <new> --q-n-step 1 then trains, selects and tests it.

Usage: .venv/bin/python prepare-v21q1.py --old-ts 20261112-2115 --new-ts <ts> --old-grid results/grid-v21-fair-ppo-sampled_...
                                         --q-grid results/grid-v21q1-fair_... --merged-grid results/grid-v21q1-merged_<ts>"""
import argparse
import json
import os
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE / 'results'
NEW_METHOD = 'fed-qlearning'

ap = argparse.ArgumentParser()
ap.add_argument('--old-ts', required=True)
ap.add_argument('--new-ts', required=True)
ap.add_argument('--old-grid', type=Path, required=True)
ap.add_argument('--q-grid', type=Path, required=True)
ap.add_argument('--merged-grid', type=Path, required=True)
# v21q2 (19 Nov 2026): every agent is chosen again with the stricter rule and tested again, so only the finished
# trainings (they hold the checkpoints) are linked; no old validation, choice or test is carried over.
ap.add_argument('--training-only', action='store_true', help='Link only the trainings (+ the always ACTIVE replay)')
args = ap.parse_args()


def say(msg):
    print(msg, flush=True)


def keep(name):
    """Everything except the old Q-learning (its folders and .stdout files)."""
    return not name.startswith(NEW_METHOD)


def link_tree(src, dst):
    """Hard-link copy of a finished run folder (symlinks inside are kept as symlinks)."""
    if not dst.exists():
        shutil.copytree(src, dst, symlinks=True, copy_function=os.link)


def copy_entries(src_dir, dst_dir, real_copy=False):
    """Every kept entry of src_dir into dst_dir: folders hard-linked (or really copied), files really copied."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(src_dir.iterdir()):
        if not keep(p.name) or (dst_dir / p.name).exists() or (dst_dir / p.name).is_symlink():
            continue
        if p.is_symlink():
            continue  # e.g. selected/fed-ppo-*: run-v21.py links PPO's choice again inside the new folder
        if p.is_dir():
            shutil.copytree(p, dst_dir / p.name, symlinks=True) if real_copy else link_tree(p, dst_dir / p.name)
        else:
            shutil.copy2(p, dst_dir / p.name)
        n += 1
    say(f'{dst_dir.relative_to(R)}: {n} entries from {src_dir.relative_to(R)}' + (' (real copies)' if real_copy else ''))


# ---- 1. merged grid: DDQN / PPO from the v21 grid, Q-learning from the v21q1 grid ----
M = args.merged_grid
M.mkdir(parents=True, exist_ok=True)
old_best = json.loads((args.old_grid / 'best.json').read_text())
q_best = json.loads((args.q_grid / 'best.json').read_text())
merged = dict(old_best, best=dict(old_best['best'], qlearning=q_best['best']['qlearning']),
              merged=dict(note='DDQN/PPO from old_grid, Q-learning (one-step) from q_grid', old_grid=str(args.old_grid), q_grid=str(args.q_grid)))
(M / 'best.json').write_text(json.dumps(merged, indent=2))
rank = [r for r in json.loads((args.old_grid / 'ranking.json').read_text()) if r['algo'] != 'qlearning']
rank += [r for r in json.loads((args.q_grid / 'ranking.json').read_text()) if r['algo'] == 'qlearning']
(M / 'ranking.json').write_text(json.dumps(rank, indent=2))
pd.concat([pd.read_csv(args.old_grid / 'ranking.csv').query("algo != 'qlearning'"),
           pd.read_csv(args.q_grid / 'ranking.csv').query("algo == 'qlearning'")]).to_csv(M / 'ranking.csv', index=False)
(M / 'ranking.txt').write_text((args.old_grid / 'ranking.txt').read_text()
                               + '\n\n=== Q-LEARNING REDONE WITH ONE-STEP UPDATES (replaces the qlearning section above) ===\n'
                               + (args.q_grid / 'ranking.txt').read_text())
(M / 'grid.stdout').write_text(f'merged grid (prepare-v21q1.py): DDQN/PPO {args.old_grid.name}, Q-learning {args.q_grid.name}\nGRID DONE\n')
say(f'merged grid {M.name}: qlearning {q_best["best"]["qlearning"]["name"]} (feasible {q_best["best"]["qlearning"]["feasible"]})')


# ---- 2. final folder: trainings, validations, tests (hard links); chosen models (real copies) ----
OLD, NEW = R / f'final-v21-sinr-reward_{args.old_ts}', R / f'final-v21-sinr-reward_{args.new_ts}'
for sub in ('training',) if args.training_only else ('training', 'evaluation', 'validation'):
    copy_entries(OLD / sub, NEW / sub)
if not args.training_only:
    copy_entries(OLD / 'selected', NEW / 'selected', real_copy=True)
    copy_entries(OLD / 'ppo-sampled' / 'validation', NEW / 'ppo-sampled' / 'validation')
    copy_entries(OLD / 'ppo-sampled' / 'selected', NEW / 'ppo-sampled' / 'selected', real_copy=True)


# ---- 3. the four test-set folders (not with --training-only: every agent is tested again) ----
for name in () if args.training_only else ('test-seeds-v21', 'test-seeds-v21-load0.3', 'test-seeds-v21-load0.5', 'test-seeds-v21-load1.0'):
    old, new = R / f'{name}_{args.old_ts}', R / f'{name}_{args.new_ts}'
    copy_entries(old / 'evaluation', new / 'evaluation')
    if not (new / 'test-set.csv').exists():
        shutil.copy2(old / 'test-set.csv', new / 'test-set.csv')


# ---- 4. always ACTIVE replay of the training episodes (complete, only read) ----
old_rep, new_rep = R / f'training-baseline-v21_{args.old_ts}', R / f'training-baseline-v21_{args.new_ts}'
if not new_rep.exists() and not new_rep.is_symlink():
    os.symlink(old_rep, new_rep)
say(f'{new_rep.name} -> {old_rep.name}; PREPARE DONE')

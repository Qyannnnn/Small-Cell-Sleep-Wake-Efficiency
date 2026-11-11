#!/usr/bin/env python3
"""v20 chain (8 Nov 2026): fair re-run of the three FEDERATED agents on the v19 network, after three fairness fixes:
  - every federated agent starts from the same model (standard FedAvg)            --fed-same-init
  - Q-learning uses 16-step returns, the same as DDQN                             --q-n-step 16
  - PPO learns in blocks of 500 steps, so FedAvg always falls at a block end      --ppo-rollout-override 500
and with ONE FedAvg interval for every agent, chosen by a small grid (user decision: shared value, 500/1000/2000).
Independent DDQN and always ACTIVE have no FedAvg, so their v19 runs are reused (identical test seeds and traffic).

Phases (the whole chain is resumable: run the same command with the same --ts and finished work is skipped):
  1. FedAvg grid training: intervals x fed-DDQN / fed-PPO / fed-Q-learning x 2 seeds, 600 episodes (all at once)
  2. grid choice: the v19 checkpoint rule per run (drop <= 5% at loads 0.3/0.7/1.0 on validation seed 90000, then the
     highest validation reward; PPO with sampled actions); the shared interval = every agent and seed feasible, then
     the highest mean validation reward (else the smallest worst drop). Each agent's own best is reported too.
  3. v20 training with the chosen interval: the 2 grid seeds are reused, 3 more seeds trained. While they train,
     the reused runs are already validated and tested on the free cores.
  4. checkpoint choice for every run (greedy; PPO also sampled into ppo-sampled/)
  5. tests: 4 sets x 150 test seeds, the Milan week, the fixed loads 0.1-2.0 on a FRESH seed (97000; v19 used the
     validation seed 90000). PPO is tested greedy and sampled ('fed-ppo-sampled').
  6. run-final-experiment.py (all tests already done, so only verification, plots, tables) + test-set analysis.

Usage: .venv/bin/python run-v20.py [--parallel 20] [--ts <YYYYMMDD-HHMM of an earlier start, to resume>]"""
import argparse, csv, json, os, shutil, statistics as st, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import envs

HERE = Path(__file__).resolve().parent
PY = str(HERE / '.venv/bin/python') if (HERE / '.venv/bin/python').exists() else sys.executable
R = HERE / 'results'


# ---- settings ----
# Everything not listed here is the v19 set-up (network, reward weights, hyperparameters from the v19 grid).
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--parallel', type=int, default=24, help='Simulations at once (24 cores; the user allowed all of them for v20)')
ap.add_argument('--ts', default=time.strftime('%Y%m%d-%H%M'), help='Start time used in every folder name (resume: the old one)')
ap.add_argument('--intervals', nargs='+', default=['500', '1000', '2000'], help='FedAvg intervals tried (multiples of the PPO block 500)')
ap.add_argument('--grid-seeds', nargs='+', default=['13', '10013'])
ap.add_argument('--seeds', nargs='+', default=['13', '10013', '20013', '30013', '40013'])
ap.add_argument('--eval-seed', default='97000', help='Fresh simulator seed of the fixed-load tests')
args = ap.parse_args()

ENV = 'v19'
COMMON = envs.ENVS[ENV]['args']
V19 = R / 'final-v19-fixed42_20261104-1215'
V19_TS = '20261104-1215'
GRID_V19 = R / 'grid-v19-fair_20261104-1215'  # each agent's own hyperparameters (unchanged)
TRACE = HERE / 'traces' / 'milan-week.csv'
EXP19 = json.loads((V19 / 'experiment.json').read_text())
FED = ['fed-ddqn', 'fed-ppo', 'fed-qlearning']
METHODS = FED + ['ind-ddqn']
LOADS = EXP19['test_loads']
DROP_LIMIT = 5.0

PIPE = R / f'pipeline-v20_{args.ts}'
GRID = R / f'grid-v20-fedavg_{args.ts}'
FINAL = R / f'final-v20-fair_{args.ts}'
SETS = {  # name -> (v20 folder, low, high, v19 folder with identical test seeds)
    'random': (R / f'test-seeds-v20_{args.ts}', '0.1', '1.0', R / f'test-seeds-v19_{V19_TS}'),
    'load0.3': (R / f'test-seeds-v20-load0.3_{args.ts}', '0.3', '0.3', R / f'test-seeds-v19-load0.3_{V19_TS}'),
    'load0.5': (R / f'test-seeds-v20-load0.5_{args.ts}', '0.5', '0.5', R / f'test-seeds-v19-load0.5_{V19_TS}'),
    'load1.0': (R / f'test-seeds-v20-load1.0_{args.ts}', '1.0', '1.0', R / f'test-seeds-v19-load1.0_{V19_TS}')}

# The v20 fixes, given to every training and to run-final-experiment.py.
V20 = ['--env', ENV, '--grid-dir', str(GRID_V19), '--episodes', '600', '--checkpoint-every', '50',
       '--q-n-step', '16', '--ppo-rollout-override', '500', '--fed-same-init']

PIPE.mkdir(parents=True, exist_ok=True)
log = open(PIPE / 'chain.log', 'a')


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


(PIPE / 'chain.json').write_text(json.dumps(dict(vars(args), grid=str(GRID), final=str(FINAL), sets={k: str(v[0]) for k, v in SETS.items()},
                                                 v20_flags=V20, v19=str(V19)), indent=2))
say(f'v20 chain start: grid {GRID.name}, final {FINAL.name}, {args.parallel} at a time')


# ---- 1. FedAvg grid training ----
# One run-final-experiment.py --train-only per interval (each trains 3 agents x 2 seeds), all intervals at once.
def grid_train(x):
    out = GRID / f'fedavg-{x}'
    return x, sh([PY, 'run-final-experiment.py', '--train-only', *V20, '--methods', *FED, '--seeds', *args.grid_seeds,
                  '--fedavg-interval', x, '--parallel', str(len(FED) * len(args.grid_seeds)), '--output', out], GRID / f'fedavg-{x}.stdout')


GRID.mkdir(parents=True, exist_ok=True)
runs = [(x, m, s) for x in args.intervals for m in FED for s in args.grid_seeds]
if not all(finished(GRID / f'fedavg-{x}' / 'training' / f'{m}-seed{s}') for x, m, s in runs):
    say(f'phase 1: FedAvg grid, {len(runs)} training runs')
    for attempt in (1, 2):  # a second attempt resumes runs cut short (resume.pt)
        with ThreadPoolExecutor(len(args.intervals)) as pool:
            for x, rc in pool.map(grid_train, args.intervals):
                say(f'grid interval {x}: exit {rc}')
        if all(finished(GRID / f'fedavg-{x}' / 'training' / f'{m}-seed{s}') for x, m, s in runs):
            break
    else:
        stop('grid training unfinished after 2 attempts')
say('phase 1 done')


# ---- 2. grid choice ----
# Checkpoint choice per run with the v19 rule (PPO sampled), then one shared interval for every agent.
def grid_select(job):
    x, m = job
    cmd = [PY, 'select-checkpoint.py', '--final-dir', GRID / f'fedavg-{x}', '--env', ENV, '--only', m, '--parallel', '8',
           '--out', GRID / f'fedavg-{x}' / f'select-{m}'] + (['--sample-actions'] if m == 'fed-ppo' else [])
    return job, sh(cmd, GRID / f'fedavg-{x}' / f'select-{m}.stdout')


def chosen(x, m, s):
    p = GRID / f'fedavg-{x}' / f'select-{m}' / 'selected' / f'{m}-seed{s}' / 'summary.json'
    return json.loads(p.read_text())['chosen'] if p.exists() else None


if not all(chosen(x, m, s) for x, m, s in runs):
    say('phase 2: checkpoint choice for every grid run')
    with ThreadPoolExecutor(3) as pool:
        for job, rc in pool.map(grid_select, [(x, m) for x in args.intervals for m in FED]):
            if rc:
                say(f'grid selection {job}: exit {rc}')
if not all(chosen(x, m, s) for x, m, s in runs):
    stop('grid checkpoint choice incomplete')

rows = [dict(interval=x, agent=m, seed=s, **{k: chosen(x, m, s)[k] for k in ('episode', 'reward', 'worst_drop_pct', 'feasible')})
        for x, m, s in runs]
with open(GRID / 'fedavg_grid.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

summary = {}
for x in args.intervals:
    mine = [r for r in rows if r['interval'] == x]
    summary[x] = dict(feasible=all(r['feasible'] for r in mine), reward=st.mean(r['reward'] for r in mine),
                      worst_drop=max(r['worst_drop_pct'] for r in mine),
                      per_agent={m: dict(reward=st.mean(r['reward'] for r in mine if r['agent'] == m),
                                         worst_drop=max(r['worst_drop_pct'] for r in mine if r['agent'] == m),
                                         feasible=all(r['feasible'] for r in mine if r['agent'] == m)) for m in FED})
ok = [x for x in args.intervals if summary[x]['feasible']]
WIN = max(ok, key=lambda x: summary[x]['reward']) if ok else min(args.intervals, key=lambda x: summary[x]['worst_drop'])
why = 'every agent and seed feasible; highest mean validation reward' if ok else 'none feasible for every agent: smallest worst drop'

own = {}  # extra information only: the interval each agent would pick for itself
for m in FED:
    mine_ok = [x for x in args.intervals if summary[x]['per_agent'][m]['feasible']]
    own[m] = max(mine_ok, key=lambda x: summary[x]['per_agent'][m]['reward']) if mine_ok else \
        min(args.intervals, key=lambda x: summary[x]['per_agent'][m]['worst_drop'])

txt = [f'FedAvg grid (v20): intervals {", ".join(args.intervals)} steps, agents {", ".join(FED)}, seeds {", ".join(args.grid_seeds)}, 600 episodes.',
       'Per run: v19 checkpoint rule (drop <= 5% at loads 0.3/0.7/1.0, validation seed 90000; then highest validation reward;',
       'PPO with sampled actions). Shared interval: every agent and seed feasible, then highest mean validation reward.', '',
       f'{"interval":>9s} {"all ok":>7s} {"mean reward":>12s} {"worst drop %":>13s}  ' + '  '.join(f'{m + " reward/worst%":>26s}' for m in FED)]
for x in args.intervals:
    s_ = summary[x]
    txt.append(f'{x:>9s} {"yes" if s_["feasible"] else "no":>7s} {s_["reward"]:12.3f} {s_["worst_drop"]:13.2f}  ' + '  '.join(
        f'{s_["per_agent"][m]["reward"]:15.3f} / {s_["per_agent"][m]["worst_drop"]:5.2f}%{"" if s_["per_agent"][m]["feasible"] else " x":2s}'
        for m in FED))
txt += ['', f'CHOSEN (shared by every agent): FedAvg every {WIN} steps ({why})',
        'Each agent\'s own best (extra information, not used): ' + ', '.join(f'{m} {own[m]}' for m in FED)]
(GRID / 'fedavg_grid.txt').write_text('\n'.join(txt) + '\n')
(GRID / 'fedavg_choice.json').write_text(json.dumps(dict(chosen=WIN, rule=why, summary=summary, own_best=own), indent=2))
say(f'phase 2 done: FedAvg every {WIN} steps ({why}); own best {own}')

try:  # bar charts: validation reward and worst drop per agent and interval
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    COLOR = {'fed-ddqn': '#1f77b4', 'fed-ppo': '#2ca02c', 'fed-qlearning': '#9467bd'}
    NAME = {'fed-ddqn': 'Federated DDQN', 'fed-ppo': 'Federated PPO (sampled)', 'fed-qlearning': 'Federated Q-learning'}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, ylabel in [(axes[0], 'reward', 'Validation reward'), (axes[1], 'worst_drop', 'Worst drop (%)')]:
        for i, m in enumerate(FED):
            xs = np.arange(len(args.intervals)) + (i - 1) * .26
            ax.bar(xs, [summary[x]['per_agent'][m][key] for x in args.intervals], .24, color=COLOR[m], label=NAME[m])
        ax.set_xticks(np.arange(len(args.intervals)))
        ax.set_xticklabels(args.intervals)
        ax.set_xlabel('FedAvg interval (steps)')
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', alpha=.3)
    axes[1].axhline(DROP_LIMIT, color='red', ls=':', lw=1.2, label='QoS limit 5%')
    axes[0].set_title('Validation reward')
    axes[1].set_title('Worst drop')
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(GRID / 'fedavg_grid.png', dpi=150)
    plt.close(fig)
except Exception as exc:  # the choice does not depend on the graph
    say(f'grid graph failed: {exc}')


# ---- 3. v20 training (and early tests of the reused runs) ----
# The 2 grid seeds of the chosen interval and the 5 v19 ind-DDQN runs are hard-linked; 3 seeds x 3 agents are trained.
TRAIN_CMD = [PY, 'run-final-experiment.py', '--train-only', *V20, '--methods', *METHODS, '--seeds', *args.seeds,
             '--fedavg-interval', WIN, '--parallel', '9', '--output', FINAL,
             '--reuse', *[f'{m}={GRID / f"fedavg-{WIN}" / "training" / m}' for m in FED], f'ind-ddqn={V19 / "training" / "ind-ddqn"}']
train_rc = {}


def final_train():
    for attempt in (1, 2):
        train_rc[attempt] = sh(TRAIN_CMD, PIPE / 'final-training.stdout')
        if all(finished(FINAL / 'training' / f'{m}-seed{s}') for m in METHODS for s in args.seeds):
            return


# ---- 4. checkpoint choice (greedy for every run; PPO also sampled) ----
def select_all(parallel):
    sh([PY, 'select-checkpoint.py', '--final-dir', FINAL, '--env', ENV, '--parallel', parallel], PIPE / 'selection.stdout')
    sh([PY, 'select-checkpoint.py', '--final-dir', FINAL, '--env', ENV, '--parallel', parallel, '--sample-actions', '--only', 'fed-ppo',
        '--out', FINAL / 'ppo-sampled'], PIPE / 'selection-ppo-sampled.stdout')


# ---- 5. tests ----
# Folder names are exactly those of run-final-experiment.py and run-test-seeds.py, so their analysis finds them.
# ind-DDQN and always ACTIVE: test sets and Milan linked from v19 (same seeds, same models); fixed loads rerun (new seed).
VARIANTS = [('fed-ddqn', 'selected', False), ('fed-ppo', 'selected', False), ('fed-qlearning', 'selected', False),
            ('fed-ppo-sampled', 'ppo-sampled/selected', True)]


def model_dir(name, sub, s):
    return FINAL / sub / f'{name.replace("-sampled", "")}-seed{s}'


def prepare_sets():
    for name, (d, lo, hi, old) in SETS.items():
        for sub in ('evaluation', 'csv', 'graphs'):
            (d / sub).mkdir(parents=True, exist_ok=True)
        if not (d / 'test-set.csv').exists():
            shutil.copy2(old / 'test-set.csv', d / 'test-set.csv')
        link(old / 'evaluation' / 'always-active', d / 'evaluation' / 'always-active')
    for day, _ in EXP19['trace_days']:
        link(V19 / 'evaluation' / f'always-active-lmilan-{day}', FINAL / 'evaluation' / f'always-active-lmilan-{day}')


def same_as_v19(s):
    """ind-DDQN seed s: the v20 checkpoint choice equals v19's, so the v19 tests of that model can be linked."""
    a, b = FINAL / 'selected' / f'ind-ddqn-seed{s}' / 'summary.json', V19 / 'selected' / f'ind-ddqn-seed{s}' / 'summary.json'
    return a.exists() and b.exists() and json.loads(a.read_text())['chosen_episode'] == json.loads(b.read_text())['chosen_episode']


def jobs_now():
    """Every test job whose model is chosen and which is not finished yet (longest first)."""
    base = str(json.loads((SETS['random'][3] / 'evaluation' / 'always-active' / 'config.json').read_text())['seed'])
    jobs = []
    models = [(n, sub, smp, s) for n, sub, smp in VARIANTS for s in args.seeds]
    models += [('ind-ddqn', 'selected', False, s) for s in args.seeds]
    for name, sub, sample, s in models:
        ck = model_dir(name, sub, s)
        if not finished(ck):
            continue
        extra = ['--sample-actions'] if sample else []
        linked = name == 'ind-ddqn' and same_as_v19(s)
        for set_name, (d, *_ , old) in SETS.items():
            out = d / 'evaluation' / f'{name}-seed{s}'
            if linked:
                link(old / 'evaluation' / f'{name}-seed{s}', out)
            jobs.append(([PY, 'evaluate-ddqn.py', *COMMON, '--checkpoint-dir', ck, '--trace', d / 'test-set.csv', '--seed', base,
                          '--load', '1', *extra], out, 150))
        for day, rows_ in EXP19['trace_days']:
            out = FINAL / 'evaluation' / f'{name}-seed{s}-lmilan-{day}'
            if linked:
                link(V19 / 'evaluation' / out.name, out)
            jobs.append(([PY, 'evaluate-ddqn.py', *COMMON, '--checkpoint-dir', ck, '--trace', TRACE, '--trace-rows', rows_,
                          '--seed', EXP19['trace_seed'], '--load', '1', *extra], out, 144))
        for load in LOADS:
            jobs.append(([PY, 'evaluate-ddqn.py', *COMMON, '--checkpoint-dir', ck, '--episodes', EXP19['eval_episodes'], '--load', load,
                          '--seed', args.eval_seed, *extra], FINAL / 'evaluation' / f'{name}-seed{s}-l{load}', 3))
    for load in LOADS:
        jobs.append(([PY, 'run-all-active-baseline.py', *COMMON, '--fixed-action', '0', '--episodes', EXP19['eval_episodes'], '--load', load,
                      '--seed', args.eval_seed], FINAL / 'evaluation' / f'always-active-l{load}', 3))
    jobs = [j for j in jobs if not finished(j[1])]
    return sorted(jobs, key=lambda j: -j[2])


def run_job(job):
    cmd, out, _ = job
    if finished(out):
        return None
    if out.exists() or out.is_symlink():
        dst = PIPE / 'incomplete' / f'{out.parent.parent.name}__{out.name}_{time.strftime("%Y%m%d-%H%M%S")}'
        dst.parent.mkdir(exist_ok=True)
        shutil.move(str(out), str(dst))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out) + '.stdout', 'w') as f:
        rc = subprocess.run([str(c) for c in cmd] + ['--max-wall-seconds', '86400', '--output', str(out)],
                            cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode
    return f'{out.parent.parent.name}/{out.name} exit={rc}' if rc else None


def run_jobs(parallel, label):
    jobs = jobs_now()
    say(f'{label}: {len(jobs)} test jobs, {parallel} at a time')
    with ThreadPoolExecutor(parallel) as pool:
        for i, f in enumerate(as_completed([pool.submit(run_job, j) for j in jobs]), 1):
            if f.result():
                say(f.result())
            if i % 25 == 0:
                say(f'{label}: {i}/{len(jobs)} done')


def reuse_links():
    """Hard-link the reused runs completely BEFORE anything reads them (run-final-experiment.py then skips them), so the
    checkpoint choice never sees a half-copied run."""
    pairs = [(GRID / f'fedavg-{WIN}' / 'training' / f'{m}-seed{s}', m, s) for m in FED for s in args.grid_seeds]
    pairs += [(V19 / 'training' / f'ind-ddqn-seed{s}', 'ind-ddqn', s) for s in args.seeds]
    for src, m, s in pairs:
        dst = FINAL / 'training' / f'{m}-seed{s}'
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + '.linking')
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(src, tmp, copy_function=os.link, symlinks=True)
            tmp.rename(dst)
            (dst / 'REUSED_FROM.txt').write_text(f'{src}\n')
    say(f'reused runs linked: {len(pairs)}')


if not all(finished(FINAL / 'training' / f'{m}-seed{s}') for m in METHODS for s in args.seeds):
    say('phase 3: v20 training (3 new seeds x 3 agents) + early tests of the reused runs on the free cores')
    reuse_links()
    trainer = threading.Thread(target=final_train)
    trainer.start()
    side = max(2, args.parallel - 9)
    prepare_sets()
    select_all(side)
    run_jobs(side, 'early tests')
    trainer.join()
    if not all(finished(FINAL / 'training' / f'{m}-seed{s}') for m in METHODS for s in args.seeds):
        stop(f'v20 training unfinished (exit codes {train_rc})')
say('phase 3 done')

say('phase 4: checkpoint choice for every run')
prepare_sets()
select_all(args.parallel)
missing = [f'{n}-seed{s}' for n, sub, _ in VARIANTS + [('ind-ddqn', 'selected', False)] for s in args.seeds if not finished(model_dir(n, sub, s))]
if missing:
    stop(f'checkpoint choice missing for {missing}')
say('phase 4 done; ind-DDQN same choice as v19: ' + ', '.join(f'{s} {same_as_v19(s)}' for s in args.seeds))

run_jobs(args.parallel, 'phase 5 tests')
left = jobs_now()
if left:
    run_jobs(args.parallel, 'phase 5 retry')
    if jobs_now():
        stop(f'{len(jobs_now())} test jobs unfinished')
say('phase 5 done')


# ---- 6. verification, plots, tables, test-set analysis ----
# run-final-experiment.py finds every test finished and only runs its verification, plot-results.py and the tables.
rc = sh([PY, 'run-final-experiment.py', *V20, '--methods', *METHODS, '--seeds', *args.seeds, '--fedavg-interval', WIN,
         '--models', 'selected', '--trace', TRACE, '--eval-seed', args.eval_seed, '--parallel', str(args.parallel), '--output', FINAL],
        PIPE / 'final-analysis.stdout')
say(f'phase 6: run-final-experiment analysis exit {rc}')

ALL = FINAL / 'models-all'  # every tested model, incl. PPO sampled, for run-test-seeds.py
for n, sub, _ in VARIANTS + [('ind-ddqn', 'selected', False)]:
    for s in args.seeds:
        link(model_dir(n, sub, s), ALL / f'{n}-seed{s}')
for name, (d, lo, hi, _) in SETS.items():
    rc = sh([PY, 'run-test-seeds.py', '--env', ENV, '--final-dir', FINAL, '--models', ALL, '--n', '150', '--low', lo, '--high', hi,
             '--output', d, '--plots-only'], d / 'analysis.stdout')
    say(f'test set {name}: analysis exit {rc}')
say('V20 DONE')

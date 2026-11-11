#!/usr/bin/env python3
"""Final experiment for the DF-DRL-ASM framework (CP2 Algorithms 1 and 2): the same federated framework
with different agents (DDQN, PPO, Q-learning), plus independent DDQN, several seeds each. Training uses
synthetic Poisson traffic; evaluation is greedy (no exploration, frozen networks) at the CP2 test loads
and on the real Milan traffic trace, against an always-ACTIVE baseline. Then verification, CSV tables
and graphs in one timestamped results folder.

Example:
  python3 run-final-experiment.py --lr 0.001 --gamma 0.99 --epsilon-horizon 40000 --target-sync 500 \
      --grid-dir results/grid-v3-ddqn_20261014-2126 --trace traces/milan-loads.csv
"""
import argparse, csv, json, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import code_version
import envs

HERE = Path(__file__).resolve().parent
PY = str(HERE / '.venv/bin/python') if (HERE / '.venv/bin/python').exists() else sys.executable
TEST_LOADS = ['0.1', '0.3', '0.5', '1', '1.5', '2']  # CP2 Algorithm 2
EVAL_SEED = '90000'  # unseen traffic: training seeds are 13.., 10013.., 20013..
TRACE_SEED = '95000'
# method -> (agent, federated)
METHODS = {'fed-ddqn': ('ddqn', True), 'fed-ppo': ('ppo', True), 'fed-qlearning': ('qlearning', True),
           'ind-ddqn': ('ddqn', False), 'ind-ppo': ('ppo', False), 'ind-qlearning': ('qlearning', False)}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--lr', default='0.001'); ap.add_argument('--gamma', default='0.99')
ap.add_argument('--epsilon-horizon', default='40000'); ap.add_argument('--target-sync', default='500')
ap.add_argument('--batch-size', default='64'); ap.add_argument('--replay-capacity', default='25000')
ap.add_argument('--hidden', nargs=2, default=['64', '64']); ap.add_argument('--weights', nargs=5, default=['1', '1', '3', '1', '0.2'])
ap.add_argument('--ppo-lr', default='0.0003'); ap.add_argument('--ppo-rollout', default='512')
ap.add_argument('--q-alpha', default='0.1')
ap.add_argument('--episodes', type=int, default=600); ap.add_argument('--warmup', default='20')
ap.add_argument('--explore-active-prob', default='0.5'); ap.add_argument('--fedavg-interval', default='100')
ap.add_argument('--fedavg-scope', default='all', choices=['all', 'hidden'])
ap.add_argument('--methods', nargs='+', default=['fed-ddqn', 'fed-ppo', 'fed-qlearning', 'ind-ddqn'], choices=list(METHODS))
ap.add_argument('--reuse', nargs='*', default=[], metavar='METHOD=PREFIX',
                help='Reuse finished training runs: PREFIX-seed<s> folders are hard-linked as METHOD-seed<s>')
ap.add_argument('--seeds', nargs='+', default=['13', '10013', '20013'])
ap.add_argument('--eval-episodes', default='3'); ap.add_argument('--parallel', type=int, default=12)
ap.add_argument('--trace', type=Path, help='Real-traffic load CSV from prepare-milan.py')
ap.add_argument('--skip-synthetic-eval', action='store_true')
ap.add_argument('--grid-dir', type=Path, help='Grid-search folder (grid-search.py); its best.json sets each agent hyperparameters')
ap.add_argument('--output', type=Path)
ap.add_argument('--name', default=None, help='Legacy folder prefix (<name>_<YYYYMMDD-HHMMSS>); default = next final-v<N>-<label>_<YYYYMMDD-HHMM>')
ap.add_argument('--label', default='3agents', help='Short description in the folder name, e.g. 3agents, ddqn-sw05')
ap.add_argument('--env', default='v9', choices=list(envs.ENVS), help='Simulated network set-up (envs.py): v9 = 7 SBS x 2 UEs, v10 = 5 SBS x 5-10 UEs')
ap.add_argument('--n-step', default='1', help='DDQN n-step returns (1 = plain DDQN, up to v17); added to the DDQN arguments, also over --grid-dir')
ap.add_argument('--checkpoint-every', default='0', help='v19: keep a model checkpoint every N training episodes, for choosing the tested model')
ap.add_argument('--train-only', action='store_true', help='v19: stop after training (the tested checkpoint is chosen afterwards by select-checkpoint.py)')
ap.add_argument('--models', default='training',
                help='Folder under the run folder whose <method>-seed<s>/agent-<i>.pt are tested (v19: selected = the chosen checkpoints)')

# v20 fairness fixes (all off by default, so earlier versions run exactly as before).
ap.add_argument('--q-n-step', default='1', help='v20: Q-learning n-step returns (16 = the same as DDQN); 1 = one-step Q-learning (up to v19)')
ap.add_argument('--ppo-rollout-override', default=None,
                help='v20: PPO steps per update, also over --grid-dir (500 so FedAvg every 500/1000/2000 steps falls at the end of a block)')
ap.add_argument('--fed-same-init', action='store_true', help='v20: every federated agent starts from the same model (standard FedAvg)')
ap.add_argument('--eval-seed', default=EVAL_SEED,
                help='Simulator seed of the fixed-load tests (v20: a fresh seed; 90000 is also the checkpoint-validation seed)')
args = ap.parse_args()
EVAL_SEED = args.eval_seed
COMMON = envs.ENVS[args.env]['args']

def next_version():
    """Long runs are numbered in sequence (final-v3, v4, v5, ...); see results/INDEX.txt."""
    used = [int(m.group(1)) for p in (HERE / 'results').iterdir()
            for m in [re.match(r'(?:final-v|FYP_DDQN_v|FYP_DFDRLASM_v)(\d+)', p.name)] if m]
    return max(used, default=3) + 1


if args.output:
    ROOT = args.output.resolve()
elif args.name:
    ROOT = (HERE / 'results' / f'{args.name}_{time.strftime("%Y%m%d-%H%M%S")}').resolve()
else:
    ROOT = (HERE / 'results' / f'final-v{next_version()}-{args.label}_{time.strftime("%Y%m%d-%H%M")}').resolve()
for sub in ('training', 'evaluation', 'checkpoints', 'csv', 'graphs', 'verification', 'grid'):
    (ROOT / sub).mkdir(parents=True, exist_ok=True)
code_version.write(ROOT)  # git commit/tag + uncommitted diff of the code that produced this folder
log = open(ROOT / 'pipeline.log', 'a')


def say(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True); log.write(line + '\n'); log.flush()


def run(cmd, out_file):
    with open(out_file, 'w') as f:
        return subprocess.run(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode


GRID_BEST = {}
if args.grid_dir and (args.grid_dir / 'best.json').exists():
    GRID_BEST = json.loads((args.grid_dir / 'best.json').read_text())['best']


def hyper(algo):
    # Later options win in the trainer, so these extras override the grid's values.
    extra = []
    if algo == 'ddqn' and args.n_step != '1':
        extra = ['--n-step', args.n_step]
    if algo == 'qlearning' and args.q_n_step != '1':
        extra = ['--n-step', args.q_n_step]
    if algo == 'ppo' and args.ppo_rollout_override:
        extra = ['--ppo-rollout', args.ppo_rollout_override]
    return hyper_base(algo) + extra


def hyper_base(algo):
    if algo in GRID_BEST:  # hyperparameters selected by grid-search.py (includes --algo, fixed values, weights)
        return list(GRID_BEST[algo]['args'])
    base = ['--algo', algo, '--gamma', args.gamma, '--weights', *args.weights, '--explore-active-prob', args.explore_active_prob]
    if algo == 'ddqn':
        return base + ['--lr', args.lr, '--epsilon-horizon', args.epsilon_horizon, '--target-sync', args.target_sync,
                       '--batch-size', args.batch_size, '--replay-capacity', args.replay_capacity, '--hidden', *args.hidden,
                       '--warmup-active-episodes', args.warmup]
    if algo == 'qlearning':
        return base + ['--lr', args.q_alpha, '--epsilon-horizon', args.epsilon_horizon, '--warmup-active-episodes', args.warmup]
    return base + ['--lr', args.ppo_lr, '--batch-size', args.batch_size, '--hidden', *args.hidden, '--ppo-rollout', args.ppo_rollout]


trace_days = []
if args.trace:
    with args.trace.open() as f:
        rows = list(csv.DictReader(f))
    for day in dict.fromkeys(r['day'] for r in rows):
        idx = [i for i, r in enumerate(rows) if r['day'] == day]
        trace_days.append((day, f'{idx[0]}:{idx[-1] + 1}'))
    shutil.copy2(args.trace, ROOT / 'grid' / args.trace.name)
    meta = args.trace.with_suffix('.json')
    if meta.exists():
        shutil.copy2(meta, ROOT / 'grid' / meta.name)

(ROOT / 'experiment.json').write_text(json.dumps(dict(vars(args), output=str(ROOT), grid_dir=str(args.grid_dir), trace=str(args.trace),
                                                       trace_days=trace_days, methods_spec={m: METHODS[m] for m in args.methods},
                                                       test_loads=TEST_LOADS, eval_seed=EVAL_SEED, trace_seed=TRACE_SEED,
                                                       common=COMMON, hyper={m: hyper(METHODS[m][0]) for m in args.methods}), indent=2))

for spec in args.reuse:
    method, prefix = spec.split('=', 1)
    for seed in args.seeds:
        src = Path(f'{prefix}-seed{seed}').resolve()
        dst = ROOT / 'training' / f'{method}-seed{seed}'
        # v20: the FedAvg grid trained only some seeds; seeds without a folder there are trained here as usual.
        if not src.exists():
            say(f'reuse {method}: no {src.name} in {src.parent}, this seed is trained')
            continue
        if not (src / 'summary.json').exists():
            raise SystemExit(f'cannot reuse {src}: no summary.json')
        if not dst.exists():
            shutil.copytree(src, dst, copy_function=os.link)
            say(f'reused {src} -> {dst.name}')


# ---- finished or not ----
# A run counts as done only when its summary.json says PASS. A crashed / killed / timed-out run (no summary,
# or status PARTIAL) is never counted as done: training resumes it, evaluation moves it aside and runs it again.
def finished(d):
    p = d / 'summary.json'
    return p.exists() and json.loads(p.read_text()).get('status') == 'PASS'


def set_aside(d):
    """Move an unfinished evaluation folder to <ROOT>/incomplete/ (kept as evidence) so it can be run again."""
    if d.exists():
        dst = ROOT / 'incomplete' / f'{d.name}_{time.strftime("%Y%m%d-%H%M%S")}'
        dst.parent.mkdir(exist_ok=True)
        shutil.move(str(d), str(dst))


def train(job):
    method, seed = job
    algo, federated = METHODS[method]
    out = ROOT / 'training' / f'{method}-seed{seed}'
    if finished(out):
        return f'{out.name} already trained'
    t0 = time.time()
    # --resume: continue from resume.pt after a crash or restart; --checkpoint-every: model checkpoints for selection.
    rc = run([PY, 'train-ddqn-mbs-experiment.py', *COMMON, *hyper(algo), '--episodes', str(args.episodes), '--load', '0',
              '--seed', seed, '--fedavg-interval', args.fedavg_interval if federated else '0', '--fedavg-scope', args.fedavg_scope,
              '--max-wall-seconds', '86400', '--resume', '--checkpoint-every', args.checkpoint_every,
              *(['--fed-same-init'] if federated and args.fed_same_init else []),
              '--output', str(out)], str(out) + '.stdout')
    return f'{out.name} training exit={rc} {int(time.time() - t0)}s'


def evaluate(job):
    kind, seed, load = job  # load is a CP2 test load or 'milan-<day>'
    name = f'{kind}-seed{seed}-l{load}' if seed else f'{kind}-l{load}'
    out = ROOT / 'evaluation' / name
    if finished(out):
        return None
    set_aside(out)
    if kind == 'always-active':
        cmd = [PY, 'run-all-active-baseline.py', *COMMON, '--fixed-action', '0']
    else:
        cmd = [PY, 'evaluate-ddqn.py', *COMMON, '--checkpoint-dir', str(ROOT / args.models / f'{kind}-seed{seed}')]
    if load.startswith('milan-'):
        rows_range = dict(trace_days)[load[6:]]
        cmd += ['--trace', str(args.trace.resolve()), '--trace-rows', rows_range, '--seed', TRACE_SEED, '--load', '1']
    else:
        cmd += ['--episodes', args.eval_episodes, '--load', load, '--seed', EVAL_SEED]
    rc = run(cmd + ['--max-wall-seconds', '86400', '--output', str(out)], str(out) + '.stdout')
    return f'{name} exit={rc}' if rc else None


jobs = [(m, s) for m in args.methods for s in args.seeds]
say(f'training {len(jobs)} runs x {args.episodes} episodes -> {ROOT}')
with ThreadPoolExecutor(args.parallel) as pool:
    for f in as_completed([pool.submit(train, j) for j in jobs]):
        say(f.result())

# v19: training only; testing runs later on the chosen checkpoints (--models selected).
if args.train_only:
    unfinished = [f'{m}-seed{s}' for m, s in jobs if not finished(ROOT / 'training' / f'{m}-seed{s}')]
    say(f'TRAINING DONE ({len(jobs) - len(unfinished)} of {len(jobs)} PASS{"; unfinished: " + ", ".join(unfinished) if unfinished else ""})')
    sys.exit(0 if not unfinished else 1)

loads = ([] if args.skip_synthetic_eval else TEST_LOADS) + [f'milan-{d}' for d, _ in trace_days]
ejobs = [(m, s, l) for m, s in jobs for l in loads] + [('always-active', '', l) for l in loads]
say(f'evaluating {len(ejobs)} jobs')
with ThreadPoolExecutor(args.parallel) as pool:
    for f in as_completed([pool.submit(evaluate, j) for j in ejobs]):
        if f.result():
            say(f.result())

for m, s in jobs:
    src = ROOT / 'training' / f'{m}-seed{s}'
    dst = ROOT / 'checkpoints' / f'{m}-seed{s}'
    dst.mkdir(exist_ok=True)
    for pt in src.glob('agent-*.pt'):
        shutil.copy2(pt, dst / pt.name)
if args.grid_dir:
    g = (HERE / args.grid_dir) if not args.grid_dir.is_absolute() else args.grid_dir
    for name in ('ranking.json', 'ranking.txt', 'ranking.csv', 'best.json', 'grid_search.png'):
        if (g / name).exists():
            shutil.copy2(g / name, ROOT / 'grid' / name)
say('checkpoints and grid ranking copied')

# Verification: unit tests and independent recalculation of logged state/reward/mask values.
V = ROOT / 'verification'
NS3 = HERE.parents[1]
env_test = next((NS3 / 'build/scratch/fyp-gym-bridge').glob('ns3.40-test-methodology-environment-*'), None)
checks = {
    'formula-tests': ['bash', '-c', f'g++ -std=c++17 -I. tests/test-methodology-formulas.cc -o "{V}/formula-tests" && "{V}/formula-tests"'],
    'ddqn-unit-tests': [PY, 'tests/test-ddqn-methodology.py'],
    'ddqn-agent-selftest': [PY, 'ddqn-agent.py'],
    'ppo-qlearning-selftest': [PY, 'rl-agents.py'],
}
if env_test:
    checks['environment-tests'] = ['bash', '-c', f'LD_LIBRARY_PATH="{NS3}/build/lib" "{env_test}"']
for name, cmd in checks.items():
    say(f'{name}: exit={run(cmd, V / f"{name}.log")}')
for m, s in jobs:
    say(f'verify-evidence {m}-seed{s}: exit={run([PY, "verify-evidence.py", str(ROOT / "training" / f"{m}-seed{s}")], V / f"verify-{m}-seed{s}.log")}')

say(f'plots: exit={run([PY, "plot-results.py", str(ROOT)], V / "plot-results.log")}')
say(f'comparison tables: exit={run([PY, "make-comparison-table.py", str(ROOT)], V / "comparison-table.log")}')
say('FINAL DONE')

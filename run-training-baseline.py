"""Always-ACTIVE baseline on the exact training episodes of a final run, so training curves can be compared with it
episode by episode (supervisor request: training graphs against episode with the baseline).

Every agent trained with seed s sees the same episodes: episode e uses simulator seed s+e and load L_e ~ U(0.3, 2.0),
with SBS i at L_e*(0.7+0.1 i). This replays those episodes with every SBS always ACTIVE: the loads come from
training/<run>-seed<s>/episodes.csv and are passed per SBS (--sbsLoads), the simulator seed is s+e again, so packet
arrivals are identical to training (checked afterwards by comparing the arrival counts per episode).

Usage: python3 run-training-baseline.py --final-dir results/final-v9-wl3_<time> [--output results/training-baseline_<time>]
Output: <output>/always-active-seed<s>/ (the usual run files) + traces/training-loads-seed<s>.csv + check.txt"""
import argparse, csv, io, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import code_version
import envs

HERE = Path(__file__).resolve().parent
PY = sys.executable
ap = argparse.ArgumentParser()
ap.add_argument('--final-dir', type=Path, required=True)
ap.add_argument('--output', type=Path)
ap.add_argument('--parallel', type=int, default=5)
ap.add_argument('--seeds', nargs='*', help='Replay only these training seeds (default: all); v17 replays one seed to save CPU')
ap.add_argument('--env', default='v9', choices=list(envs.ENVS), help='Network set-up of the final run (envs.py)')
args = ap.parse_args()
COMMON = envs.ENVS[args.env]['args']
NSBS = envs.ENVS[args.env]['sbs']
FIN = args.final_dir.resolve()
OUT = (args.output or HERE / 'results' / f'training-baseline_{time.strftime("%Y%m%d-%H%M")}').resolve()
(OUT / 'traces').mkdir(parents=True, exist_ok=True)
code_version.write(OUT)
log = open(OUT / 'pipeline.log', 'a')


def say(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True); log.write(line + '\n'); log.flush()


def training_run(seed):
    """Any trained run with this seed (all methods with one seed share the episode loads); the longest one, so a run cut short
    (v17: laptop reboot during DDQN training) does not shorten the replay."""
    runs = sorted(p for p in (FIN / 'training').glob(f'*-seed{seed}') if p.is_dir() and (p / 'episodes.csv').exists())
    return max(runs, key=lambda p: sum(1 for _ in open(p / 'episodes.csv', errors='replace')))


def make_trace(seed):
    loads = {}
    for r in csv.DictReader(open(training_run(seed) / 'episodes.csv')):
        loads.setdefault(int(r['episode']), r['load'])
    path = OUT / 'traces' / f'training-loads-seed{seed}.csv'
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['day', 'slot', 'time', 'mean_load'] + [f'sbs{i}' for i in range(NSBS)])
        for e in sorted(loads):
            L = float(loads[e])
            w.writerow(['training', e, f'episode {e}', loads[e]] + [repr(x) for x in envs.sbs_loads(args.env, L)])  # same per-SBS loads as training
    return path, len(loads)


def replayed(seed):
    """Episodes a replay finished (0 when it has no summary.json, i.e. it was cut short)."""
    out = OUT / f'always-active-seed{seed}'
    if not (out / 'summary.json').exists() or not (out / 'episodes.csv').exists():
        return 0
    return len({r['episode'] for r in csv.DictReader(open(out / 'episodes.csv'))})


# ---- one replay ----
# A replay cut short (no summary.json: killed by a pause, battery stop or restart) cannot resume, so it is moved to
# <output>/incomplete/ (kept as evidence) and run again from episode 0.
def run(seed):
    trace, n = make_trace(seed)
    out = OUT / f'always-active-seed{seed}'
    if (out / 'summary.json').exists():
        return f'seed {seed}: already done'
    if out.exists():
        aside = OUT / 'incomplete' / f'{out.name}_{time.strftime("%Y%m%d-%H%M%S")}'
        aside.parent.mkdir(exist_ok=True)
        shutil.move(str(out), str(aside))
        if Path(str(out) + '.stdout').exists():
            shutil.move(str(out) + '.stdout', str(aside) + '.stdout')
    t0 = time.time()
    with open(str(out) + '.stdout', 'w') as f:
        rc = subprocess.run([PY, 'run-all-active-baseline.py', *COMMON, '--fixed-action', '0', '--trace', str(trace), '--seed', seed,
                             '--load', '1', '--max-wall-seconds', '86400', '--output', str(out)], cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode
    return f'seed {seed}: {n} episodes exit={rc} {int(time.time() - t0)}s'


def arrivals(run_dir, steps_csv):
    """Packet arrivals per episode (all SBSs) from a run's steps.csv (plain file or inside raw-logs.tar.xz)."""
    if (run_dir / steps_csv).exists():
        text = (run_dir / steps_csv).read_text()
    else:
        text = subprocess.run(['tar', '-xJOf', str(run_dir / 'raw-logs.tar.xz'), steps_csv], capture_output=True, check=True, text=True).stdout
    a = {}
    for r in csv.DictReader(io.StringIO(text)):
        a[int(r['episode'])] = a.get(int(r['episode']), 0) + int(float(r['arrivals']))
    return a


seeds = sorted({p.name.rsplit('-seed', 1)[1] for p in (FIN / 'training').glob('*-seed*') if p.is_dir()}, key=int)
if args.seeds:
    seeds = [s for s in seeds if s in args.seeds]
say(f'always-ACTIVE replay of the training episodes of {FIN.name}, seeds {seeds} -> {OUT}')
with ThreadPoolExecutor(args.parallel) as ex:
    for msg in ex.map(run, seeds):
        say(msg)

# ---- complete or not ----
# check.txt means "replay complete": written only when every seed replayed every training episode. Otherwise
# check-incomplete.txt and exit 1, so nothing downstream takes a cut-short replay for a finished one.
short = [f'seed {s}: {replayed(s)} of {make_trace(s)[1]} episodes' for s in seeds if replayed(s) < make_trace(s)[1]]
if short:
    (OUT / 'check-incomplete.txt').write_text('\n'.join(short) + '\n')
    say('INCOMPLETE: ' + '; '.join(short))
    sys.exit(1)
(OUT / 'check-incomplete.txt').unlink(missing_ok=True)

# check: identical packet arrivals per episode in training and in the replay
lines = []
for s in seeds:
    tr, bl = arrivals(training_run(s), 'steps.csv'), arrivals(OUT / f'always-active-seed{s}', 'steps.csv')
    same = sum(tr.get(e) == bl.get(e) for e in bl)
    lines.append(f'seed {s}: {same} of {len(bl)} episodes have identical packet arrivals to training run {training_run(s).name}')
(OUT / 'check.txt').write_text('\n'.join(lines) + '\n')
for l in lines:
    say(l)
say('DONE')

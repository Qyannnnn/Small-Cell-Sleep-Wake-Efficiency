"""Test every trained model of a final run on N test seeds (supervisor request: evaluation over many test seeds).

Test seed k (k = 0..N-1) is one 128 ms test episode with simulator seed BASE+k and a load L_k drawn once from
U(LOW, HIGH) (SBS i at L_k*(0.7+0.1 i), the simulator's default split). The test set is written to
<output>/test-set.csv and the same set is used for every model and for always ACTIVE. Policies are frozen and greedy
(evaluate-ddqn.py), no training. Seeds BASE.. are not used anywhere in training (13.., 10013..), validation (1000)
or the earlier tests (90000.., 95000..).

Usage: python3 run-test-seeds.py --final-dir results/final-v9-wl3_<time> [--n 150] [--low 0.1 --high 1.0]
Output: <output>/evaluation/<method>-seed<s>/, csv/test_seed_metrics.csv (one row per model and test seed),
csv/test_seed_summary.csv, graphs/21_test_seed_*.png, summary.txt"""
import argparse, csv, importlib.util, json, shutil, statistics as st, subprocess, sys, time, warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np

import code_version
import envs

HERE = Path(__file__).resolve().parent
PY = sys.executable
spec = importlib.util.spec_from_file_location('pem', HERE / 'plot-episode-metrics.py'); pem = importlib.util.module_from_spec(spec)
sys.modules['pem'] = pem  # so worker processes can find pem.per_episode
spec.loader.exec_module(pem)

ap = argparse.ArgumentParser()
ap.add_argument('--final-dir', type=Path, required=True)
ap.add_argument('--output', type=Path)
ap.add_argument('--n', type=int, default=150)
ap.add_argument('--base', type=int, default=91000, help='Simulator seed of test seed 0 (test seed k uses BASE+k)')
ap.add_argument('--low', type=float, default=0.1); ap.add_argument('--high', type=float, default=1.0)
ap.add_argument('--parallel', type=int, default=18)
ap.add_argument('--plots-only', action='store_true')
ap.add_argument('--env', default='v9', choices=list(envs.ENVS), help='Network set-up of the final run (envs.py)')
ap.add_argument('--models', default='training',
                help='Folder under --final-dir whose <method>-seed<s>/agent-<i>.pt are tested (v19: selected = the chosen checkpoints)')
ap.add_argument('--sample-actions', action='store_true', help='PPO only: sample actions instead of argmax (evaluate-ddqn.py)')
ap.add_argument('--steps', type=int, default=0,
                help='Test episode length in 1 ms steps (0 = the env value, 128). Longer test episodes average out short '
                     'traffic bursts, so each test seed gives a steadier value (user, 19 Nov 2026); the models are unchanged')
ap.add_argument('--methods', nargs='+', default=None,
                help='Only these methods (e.g. always-active fed-ddqn); default every model + always ACTIVE')
args = ap.parse_args()

# ---- network settings; --steps replaces the env's episode length (the policies have no time-in-episode input) ----
COMMON = list(envs.ENVS[args.env]['args'])
if args.steps:
    COMMON[COMMON.index('--steps') + 1] = str(args.steps)
STEPS = int(COMMON[COMMON.index('--steps') + 1])
NSBS = envs.ENVS[args.env]['sbs']
FIN = args.final_dir.resolve()
OUT = (args.output or HERE / 'results' / f'test-seeds-{FIN.name.split("_")[0].replace("final-", "")}_{time.strftime("%Y%m%d-%H%M")}').resolve()
for sub in ('evaluation', 'csv', 'graphs'):
    (OUT / sub).mkdir(parents=True, exist_ok=True)
log = open(OUT / 'pipeline.log', 'a')


def say(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True); log.write(line + '\n'); log.flush()


FIXED = args.low == args.high  # --low 0.5 --high 0.5: every test seed at the same load, only the traffic randomness changes
LOADTXT = f'load {args.low:g} fixed' if FIXED else f'load U({args.low:g}, {args.high:g})'
TEST = OUT / 'test-set.csv'
if not TEST.exists():
    rng = np.random.default_rng(args.base)
    with open(TEST, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['day', 'slot', 'time', 'mean_load'] + [f'sbs{i}' for i in range(NSBS)] + ['simulator_seed'])
        for k in range(args.n):
            L = float(rng.uniform(args.low, args.high))
            w.writerow(['test', k, f'test seed {k + 1}', repr(L)] + [repr(x) for x in envs.sbs_loads(args.env, L)] + [args.base + k])

# ---- finished or not ----
# A run counts as done only when its summary.json says PASS. An unfinished test (crash, restart, timeout) is moved to
# <output>/incomplete/ (kept as evidence) and run again, never counted as done.
def finished(d):
    p = d / 'summary.json'
    return p.exists() and json.loads(p.read_text()).get('status') == 'PASS'


def set_aside(d):
    if d.exists():
        dst = OUT / 'incomplete' / f'{d.name}_{time.strftime("%Y%m%d-%H%M%S")}'
        dst.parent.mkdir(exist_ok=True)
        shutil.move(str(d), str(dst))


runs = [(p.name.rsplit('-seed', 1)[0], p.name.rsplit('-seed', 1)[1], p) for p in sorted((FIN / args.models).glob('*-seed*'))
        if p.is_dir() and finished(p)]
if args.methods:
    runs = [r for r in runs if r[0] in args.methods]
WITH_AA = not args.methods or 'always-active' in args.methods


def evaluate(job):
    method, seed, ckpt = job
    name = f'{method}-seed{seed}' if seed else method
    out = OUT / 'evaluation' / name
    if finished(out):
        return f'{name} already done'
    set_aside(out)
    cmd = [PY, 'run-all-active-baseline.py', *COMMON, '--fixed-action', '0'] if method == 'always-active' else \
          [PY, 'evaluate-ddqn.py', *COMMON, '--checkpoint-dir', str(ckpt)] + (['--sample-actions'] if args.sample_actions else [])
    t0 = time.time()
    with open(str(out) + '.stdout', 'w') as f:
        rc = subprocess.run(cmd + ['--trace', str(TEST), '--seed', str(args.base), '--load', '1', '--max-wall-seconds', '86400',
                                   '--output', str(out)], cwd=HERE, stdout=f, stderr=subprocess.STDOUT).returncode
    return f'{name} exit={rc} {int(time.time() - t0)}s'


if not args.plots_only:
    code_version.write(OUT)
    say(f'{len(runs)} models{" + always ACTIVE" if WITH_AA else ""} x {args.n} test seeds of {STEPS} steps '
        f'(sim seeds {args.base}..{args.base + args.n - 1}, {LOADTXT}) -> {OUT}')
    jobs = ([('always-active', '', None)] if WITH_AA else []) + runs
    with ThreadPoolExecutor(args.parallel) as ex:
        for msg in ex.map(evaluate, jobs):
            say(msg)

# metrics per model and test seed (same definitions as the training graphs)
done = [(m, s, OUT / 'evaluation' / (f'{m}-seed{s}' if s else m)) for m, s, _ in [('always-active', '', None)] + runs]
done = [(m, s, d, None) for m, s, d in done if finished(d)]
with ProcessPoolExecutor(min(20, len(done))) as ex:
    rows = [r for rs in ex.map(pem.per_episode, done) for r in rs]
loads = {int(r['slot']): float(r['mean_load']) for r in csv.DictReader(open(TEST))}
for r in rows:
    r['test_seed'] = r.pop('episode') + 1; r['load'] = loads[r['test_seed'] - 1]
keys = ['method', 'seed', 'test_seed', 'load'] + [k for k in rows[0] if k not in ('method', 'seed', 'test_seed', 'load')]
with open(OUT / 'csv' / 'test_seed_metrics.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

# (key, axis label with unit, decimals, short title); reward_w = reward with the run's own weights (v19: 1, 2, 3, 2, 0.2)
METRICS = [('sinr_db', 'SINR (dB)', 1, 'SINR while serving'), ('sbs_power_w', 'SBS power (W)', 2, 'SBS power'),
           ('ee_network_mbit_per_j', 'Network EE (Mbit/J)', 2, 'Network EE (assumed MBS power)'),
           ('ee_mbit_per_j', 'SBS energy efficiency (Mbit/J)', 2, 'SBS energy efficiency'),
           ('drop_pct', 'Packet drop (%)', 2, 'Packet drop'), ('reward_w', 'Reward (per SBS per step)', 3, 'Reward'),
           ('delay_ms', 'Delay (ms)', 1, 'Delay'), ('throughput_mbps_per_sbs', 'Throughput (Mbps per SBS)', 2, 'Throughput'),
           ('switches_per_sbs_per_s', 'Switches (per SBS per s)', 0, 'Mode switches')]
by = defaultdict(lambda: defaultdict(dict))  # method -> test seed -> training seed -> row
for r in rows:
    by[r['method']][r['test_seed']][r['seed']] = r
base = {k: v[''] for k, v in by['always-active'].items()}
summary, txt = [], [f'{args.n} test seeds, {LOADTXT} per test seed; per model and test seed: one 128 ms episode, {NSBS} SBSs.',
                    'mean over test seeds (of the mean over training seeds); sd_test = spread over test seeds; sd_train = spread of the',
                    'training-seed means; energy saving = 1 - SBS power / always ACTIVE power on the same test seed.', '']
for m in pem.LABEL:
    if m not in by:
        continue
    seeds = sorted({s for t in by[m].values() for s in t})
    line = dict(method=m, models=len(seeds), test_seeds=len(by[m]))
    for k, _, _, _ in METRICS:
        per_test = [np.nanmean([float(by[m][t][s][k]) for s in seeds]) for t in sorted(by[m])]
        per_train = [np.nanmean([float(by[m][t][s][k]) for t in by[m]]) for s in seeds]
        line[k] = np.nanmean(per_test); line[k + '_sd_test'] = float(np.nanstd(per_test, ddof=1))
        line[k + '_sd_train'] = float(np.std(per_train, ddof=1)) if len(per_train) > 1 else 0.0
    sav = [100 * (1 - np.mean([float(by[m][t][s]['sbs_power_w']) for s in seeds]) / float(base[t]['sbs_power_w'])) for t in sorted(by[m])]
    line['energy_saving_pct'] = float(np.mean(sav)); line['energy_saving_pct_sd_test'] = float(np.std(sav, ddof=1))
    worst = [float(by[m][t][s]['drop_pct']) for t in by[m] for s in seeds]
    line['drop_pct_worst'] = max(worst); line['test_seeds_mean_drop_over_5pct'] = sum(
        np.mean([float(by[m][t][s]['drop_pct']) for s in seeds]) > 5 for t in by[m])
    summary.append(line)
    txt.append(f"{m:14s} saving {line['energy_saving_pct']:5.1f} ± {line['energy_saving_pct_sd_test']:4.1f}%  "
               f"drop {line['drop_pct']:4.2f} ± {line['drop_pct_sd_test']:4.2f}% (sd over training seeds {line['drop_pct_sd_train']:.2f}; "
               f"worst single model and test seed {line['drop_pct_worst']:.1f}%; test seeds with mean drop > 5%: {line['test_seeds_mean_drop_over_5pct']})  "
               f"SINR {line['sinr_db']:.1f} ± {line['sinr_db_sd_test']:.1f} dB  network EE (assumed MBS power) {line['ee_network_mbit_per_j']:.2f} Mbit/J  "
               f"SBS EE {line['ee_mbit_per_j']:.2f} Mbit/J  reward {line['reward_w']:.3f} ± {line['reward_w_sd_test']:.3f}")
with open(OUT / 'csv' / 'test_seed_summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
(OUT / 'summary.txt').write_text('\n'.join(txt) + '\n')
print('\n'.join(txt))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def limits(ax, k):
    """Reference lines: the CP2 QoS limit on drop; the SINR quality levels on SINR."""
    if k == 'drop_pct':
        ax.axhline(5, color='red', ls=':', lw=1.2, label='QoS limit 5%')
    if k == 'sinr_db':
        for yv, lab in pem.SINR_LEVELS:
            ax.axhline(yv, color='red', ls=':', lw=1.1)
            ax.text(1.0, yv, f' {lab}', color='red', va='center', fontsize=8, transform=ax.get_yaxis_transform())


def series(m, k, per_model=False):
    """Test seeds 1..N and, for each, the value averaged over the 5 trained models of method m.
    With per_model=True also the values of each model (rows = models), for the band."""
    seeds = sorted({s for t in by[m].values() for s in t})
    ts = sorted(by[m])
    v = np.array([[float(by[m][t][s][k]) for s in seeds] for t in ts])
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mean = np.nanmean(v, 1)
    return (ts, mean, v.T) if per_model else (ts, mean)


for k, ylabel, dec, title in METRICS:

    # ---- 21: value per test seed ----
    # x = test seed (1..N, each one unseen traffic pattern); one dot per test seed = mean of the 5 trained models.
    # v9 look (user chose it, 8 Nov): bold = mean of the 5 trained models, centred 11-test-seed moving average;
    # band = lowest to highest model after the same average on each model's own curve.
    # Neighbouring test seeds are unrelated, so the bold line shows each method's average level, not a trend.
    # Always ACTIVE = dashed dark grey line, no band (one run).
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for m in pem.LABEL:
        if m not in by:
            continue
        ts, y, models = series(m, k, per_model=True)
        aa = m == 'always-active'
        if not aa and len(models) > 1:
            pem.band(ax, ts, models, 11, pem.COLOR[m], centered=True)
        ax.plot(ts, pem.smooth(y, 11, centered=True), lw=1.8, ls='--' if aa else '-', color='#333333' if aa else pem.COLOR[m], label=pem.LABEL[m])
    limits(ax, k)
    ax.set_xlabel('Test seed')
    ax.set_ylabel(ylabel)
    ax.set_title(f'{title} ({LOADTXT})', fontsize=11)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8, loc='best', markerscale=2)
    fig.tight_layout()
    fig.savefig(OUT / 'graphs' / f'21_test_seed_{k}.png', dpi=150)
    plt.close(fig)

    # ---- 21b: the same dots against the load of each test seed (random-load set only) ----
    # Shows how much of the up-and-down between test seeds is just the load. Dots only, no fitted line.
    if FIXED:
        continue
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for m in pem.LABEL:
        if m not in by:
            continue
        ts, y = series(m, k)
        ax.plot([loads[t - 1] for t in ts], y, ls='none', marker='o', ms=3, alpha=.6, color=pem.COLOR[m], label=pem.LABEL[m])
    limits(ax, k)
    ax.set_xlabel('Load')
    ax.set_ylabel(ylabel)
    ax.set_title(f'{title} vs load', fontsize=11)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8, loc='best', markerscale=2)
    fig.tight_layout()
    fig.savefig(OUT / 'graphs' / f'21b_test_seed_{k}_vs_load.png', dpi=150)
    plt.close(fig)
say(f'DONE: {len(rows)} test episodes analysed; summary.txt, csv/, graphs/21_test_seed_*.png')

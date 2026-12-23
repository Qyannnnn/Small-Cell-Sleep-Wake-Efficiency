"""v22 report graph set (27 Nov 2026; user: "do a v22 version with training, testing and Milan graphs; SINR around
good-excellent, as dB vs episode"). Same graphs and look as the v21 report set (plot-v21-report.py, reused): faint thin
line = real value (mean of the 5 trained models), bold line = moving average (training 25 episodes trailing, tests 11
centred, Milan 7 centred), no bands, Always ACTIVE dashed, EE in kbit/J, power = total of the 5 SBSs.

v22 changes:
  * methods (legend order PPO -> DDQN -> Q-learning -> Always ACTIVE): PPO = the fixed PPO, --fix vn (default; user
    27 Nov 21:40: "PPO + VN (official), use this version for all") = value normalisation, the regrid's choice;
    --fix vne = value normalisation + entropy 0.05 (alternative); fed / ind DDQN, fed Q-learning;
  * 1500-byte packets (EE), 1,000 training episodes, Always ACTIVE replay of the training episodes in 100-episode chunks;
  * SINR (05) = per-user downlink SINR on the SERVING link, S / (I + N), Razzac et al. 2023 [29] Eq. 2: the user's SBS
    if it served the user in the episode, otherwise the MBS; per episode the mean (dB) over the users; class lines
    Excellent >= 20, Good 13-20, Fair 0-13, Poor < 0 dB;
  * main test set: x = test seed (150 seeds, user 27 Nov), each seed = mean of its three loads 0.3 / 0.5 / 1.0;
  * extra graphs: training 11 packet drop, 12 reward gain over Always ACTIVE, 13 convergence panels; testing 11 load
    effect, 12 packet drop, 13 reward gain; 4-summary = one figure of every final test result.
3-milan is made when every model has finished the Milan week (run again later; finished parts are just re-drawn).
Usage: .venv/bin/python plot-v22b-report.py --out results/v22-report-graphs_<YYYYMMDD-HHMM>
"""
import argparse
import functools
import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE / 'results'
FINAL = R / 'final-v22b_20261125-1338'
SEEDS = ['13', '10013', '20013', '30013', '40013']


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- the v21 report code + the v22 settings ----

rep = load('rep', HERE / 'plot-v21-report.py')
sinr_train = load('sinr_train', HERE / 'plot-v22b-ue-sinr-training.py')    # serving-link user SINR per episode
sinr_test = load('sinr_test', HERE / 'plot-v22b-ue-sinr-tests.py')
sinr_train.LINK = sinr_test.LINK = 'serving'

LABEL = {'fed-ppo': 'Federated PPO', 'ind-ppo': 'Independent PPO', 'fed-ddqn': 'Federated DDQN',
         'ind-ddqn': 'Independent DDQN', 'fed-qlearning': 'Federated Q-learning', 'always-active': 'Always ACTIVE'}
COLOR = {'fed-ppo': '#2ca02c', 'ind-ppo': '#d62728', 'fed-ddqn': '#1f77b4', 'ind-ddqn': '#ff7f0e',
         'fed-qlearning': '#9467bd', 'always-active': '#333333'}
# PPO version (user, 27 Nov 21:40: "PPO + VN (official), use this version, change for all"): --fix vn (default) =
# value normalisation (the regrid's choice), --fix vne = value normalisation + entropy 0.05. Set in main.
FIX_FOLDERS = {'vn': ('training-ppo-fix', 'tests-ppo-fix', 'all-vn'),
               'vne': ('training-ppo-fix-ent0.05', 'tests-ppo-fix-ent0.05', 'all-vne')}
WHERE = {'fed-ddqn': 'training', 'ind-ddqn': 'training', 'fed-qlearning': 'training'}
TEST_WHERE = {'fed-ddqn': 'tests', 'ind-ddqn': 'tests', 'fed-qlearning': 'tests', 'always-active': 'tests'}
GRAPH_SET = 'all-vn'


def use_fix(fix):
    global GRAPH_SET
    train, test, GRAPH_SET = FIX_FOLDERS[fix]
    WHERE.update({'fed-ppo': train, 'ind-ppo': train})
    TEST_WHERE.update({'fed-ppo': test, 'ind-ppo': test})
for mod in (rep.tr, rep.tt.tr):
    mod.PACKET_BITS = 1500 * 8
    mod.LABEL, mod.COLOR = dict(LABEL), dict(COLOR)
rep.tt.METHODS = [m for m in LABEL if m != 'always-active']
rep.WARMUP_METHODS = ('fed-ddqn', 'ind-ddqn', 'fed-qlearning')
SINR_LABEL = 'User SINR, serving link, S / (I + N) (dB)'


def with_sinr(df, sinr):
    df['user_sinr_db'] = sinr.reindex(df.index)
    return df


# ---- 1-training ----

def training(out):
    runs = {}
    for m in [k for k in LABEL if k != 'always-active']:          # legend order PPO -> DDQN -> Q-learning
        folder = WHERE[m]
        for s in SEEDS:
            p = FINAL / folder / f'{m}-seed{s}'
            runs[(m, s)] = with_sinr(rep.tr.per_episode(p), sinr_train.user_sinr(p))
            print('read', folder, p.name, flush=True)
    for s in SEEDS:
        parts = []
        for d in sorted((FINAL / 'replay').glob(f'always-active-seed{s}-ep*')):
            if d.is_dir():
                first = int(d.name.rsplit('-ep', 1)[1])
                df = with_sinr(rep.tr.per_episode(d), sinr_train.user_sinr(d))
                df.index = df.index + first
                parts.append(df)
        runs[('always-active', s)] = pd.concat(parts).sort_index()
    runs = rep.report_units(runs)
    agents = {k: v for k, v in runs.items() if k[0] != 'always-active'}
    n = 1000
    tf = rep.train_figure
    made = [tf(agents, 'reward', 'Reward (points per SBS per step)', 'Training reward', '01_reward.png', out, ystep=100),
            # agents only (user 29 Nov: "reward split in training no need show Always ACTIVE")
            rep.tr.reward_split(agents, out, {f'last 50 training episodes ({n - 50}-{n - 1}, converged)': (n - 50, n - 1)},
                                fname='02_reward_split.png'),
            tf(runs, 'ee_kbit_per_j', 'SBS EE (kbit/J)', 'SBS energy efficiency', '03_ee.png', out, ystep=100),
            tf(runs, 'power_total_w', 'Total power consumption of the 5 SBSs (W)', 'SBS power consumption',
               '04_power.png', out),
            tf(runs, 'user_sinr_db', SINR_LABEL, 'User downlink SINR', '05_sinr.png', out, classes=True, ylim=(-3, 30)),
            *rep.term_graphs(tf, agents, out, 'Training reward term'),
            *rep.baseline_graphs(tf, runs, out, 'training', '11')]
    src = R / 'v22b-training-graphs-ppofix_20261127-1215' / GRAPH_SET / 'graphs' / '10_convergence_panels.png'
    if src.exists():
        shutil.copy(src, out / '13_convergence_panels.png')
        made.append('13_convergence_panels.png')
    return made


# ---- test sets: run name -> per-episode table (+ serving-link user SINR) ----

def read_parts(m, name, parts):
    pieces = []
    for sub, off in parts:
        p = FINAL / TEST_WHERE[m] / sub.format(n=name)
        if not ((p / 'summary.json').exists() and '"PASS"' in (p / 'summary.json').read_text()):
            return None
        df = with_sinr(rep.tr.per_episode(p), sinr_test.user_sinr(p, 0))
        df.index = df.index + off
        pieces.append(df)
    return pd.concat(pieces).sort_index()


def read_test_set(parts):
    runs = {}
    aa = read_parts('always-active', 'always-active', parts)
    if aa is None:
        return None
    for m in LABEL:
        if m == 'always-active':
            continue
        for s in SEEDS:
            df = read_parts(m, f'{m}-seed{s}', parts)
            if df is None:
                return None
            runs[(m, s)] = df
    for s in SEEDS:
        runs[('always-active', s)] = aa.copy()
    return rep.report_units(runs)


# ---- 2-testing: x = test seed (150), each seed = the mean of its three loads 0.3 / 0.5 / 1.0 ----
# User (27 Nov 22:00): "for test plot use test seeds as x axis, 150 test seeds". Test seed k (simulator seed 91000 + k)
# was run at all three loads, so per seed every column is the mean over the three load episodes (the three load sets
# merged into one 150-seed curve, user 24 Nov). 11_load_effect still shows each load on its own.

def by_seed(sets):
    return {key: pd.concat([s[key] for s in sets]).groupby(level=0).mean(numeric_only=True) for key in sets[0]}


TEST_LOADS = ('0.3', '0.5', '1.0')   # --test-loads (user 29 Nov: "show only load 0.3")
SHORT_TITLES = False                  # --short-titles (user 29 Nov: test titles without the "(150 test seeds, ...)" part)
TEST_WINDOW = 11                      # --test-window: test-seed moving average of the bold line (user 29 Nov: 31)
TEST_REWARD_YLIM = None               # --test-reward-ylim LO HI (user 29 Nov: same scale as training, -300 500)


def testing(out):
    runs = by_seed([read_test_set([(f'load{l}/{{n}}', 0)]) for l in TEST_LOADS])
    agents = {k: v for k, v in runs.items() if k[0] != 'always-active'}
    tag = ('150 test seeds, mean of loads ' + ' / '.join(TEST_LOADS) if len(TEST_LOADS) > 1
           else f'150 test seeds, load {TEST_LOADS[0]}')

    def title(name):   # graph title with or without the test-set tag
        return name if SHORT_TITLES else f'{name} ({tag})'

    # x = 'Test seed', centred moving average over TEST_WINDOW seeds (11 by default)
    tf = functools.partial(rep.line_figure, xlabel='Test seed', window=TEST_WINDOW, centered=True)
    made = [tf(runs, 'reward', 'Reward (points per SBS per step)', title('Test reward'), '01_reward.png', out,
               ystep=100, ylim=TEST_REWARD_YLIM),
            rep.tt.tr.reward_split(runs, out, {'All test seeds' if SHORT_TITLES else f'all {tag}': (0, 149)},
                                   fname='02_reward_split.png'),
            tf(runs, 'ee_kbit_per_j', 'SBS EE (kbit/J)', title('SBS energy efficiency'), '03_ee.png', out, ystep=100),
            tf(runs, 'power_w', 'SBS power consumption (% of Always ACTIVE)',
               title('SBS power consumption vs Always ACTIVE'), '04_power_pct.png', out, pct=True),
            tf(runs, 'user_sinr_db', SINR_LABEL, title('User downlink SINR'), '05_sinr.png', out, classes=True,
               ylim=(-3, 30)),
            *rep.term_graphs(tf, agents, out, 'Test reward term', '' if SHORT_TITLES else tag)]
    src = R / 'v22b-test-graphs-ppofix_20261127-2030' / GRAPH_SET / 'graphs' / '09_load_effect.png'
    if src.exists():
        shutil.copy(src, out / '11_load_effect.png')
        made.append('11_load_effect.png')
    return made + [tf(runs, 'drop_pct', 'Packet drop (%)', title('Packet drop'), '12_packet_drop.png', out, qos=5),
                   tf(runs, 'reward', 'Reward gain over Always ACTIVE (points per SBS per step)',
                      title('Reward gain over Always ACTIVE'), '13_reward_gain.png', out, gain=True)]


# ---- 3-milan: real traffic, 1,008 ten-minute slots ----

def milan(out):
    runs = read_test_set([(f'milan/{{n}}-rows{a:04d}', a) for a in range(0, 1008, 126)])
    if runs is None:
        print('3-milan: Milan tests not finished for every model - skipped (run again later)')
        return []
    tag = 'Milan week, 1008 episodes'
    mf = rep.milan_figure
    return [mf(runs, 'reward', 'Reward (points per SBS per step)', f'Test reward ({tag})', '01_reward.png', out,
               ystep=100),
            rep.tt.tr.reward_split(runs, out, {f'all {tag}': (0, 1007)}, fname='02_reward_split.png'),
            mf(runs, 'ee_kbit_per_j', 'SBS EE (kbit/J)', f'SBS energy efficiency ({tag})', '03_ee.png', out),
            mf(runs, 'power_w', 'SBS power consumption (% of Always ACTIVE)',
               f'SBS power consumption vs Always ACTIVE ({tag})', '04_power_pct.png', out, pct=True),
            mf(runs, 'user_sinr_db', SINR_LABEL, f'User downlink SINR ({tag})', '05_sinr.png', out, classes=True,
               ylim=(-3, 30)),
            *rep.baseline_graphs(mf, runs, out, tag, '06')]


# ---- main: graphs, summary figure, one PDF ----

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--parts', nargs='+', default=['training', 'testing', 'milan'])
    ap.add_argument('--fix', choices=['vn', 'vne'], default='vn', help='PPO version: vn (official) or vne')
    ap.add_argument('--summary', type=Path, default=R / 'v22b-summary_20261127-2140' / 'summary_all.png')
    ap.add_argument('--drop', nargs='*', default=[],
                    help='method keys to leave out of every graph, e.g. --drop ind-ppo (user 29 Nov: report uses 5 '
                         'agents: fed DDQN, ind DDQN, fed PPO, fed Q-learning, Always ACTIVE)')
    ap.add_argument('--q-fix', action='store_true',
                    help='Fed Q-learning = the re-tuned tabular Q-learning (Q fix round 10, n8-lr0.02; '
                         'final-v22b/training-q-fix + tests-q-fix) instead of the original one')
    ap.add_argument('--test-window', type=int, default=11, help='test-seed moving average of the bold line')
    ap.add_argument('--test-reward-ylim', type=float, nargs=2, default=None, help='y range of the test reward graph')
    ap.add_argument('--short-titles', action='store_true',
                    help='testing graph titles without the "(150 test seeds, load ...)" part')
    ap.add_argument('--test-loads', nargs='+', default=['0.3', '0.5', '1.0'],
                    help='loads of the 2-testing graphs (each test seed = mean of these loads); e.g. --test-loads 0.3')
    args = ap.parse_args()
    use_fix(args.fix)
    TEST_LOADS = tuple(args.test_loads)
    SHORT_TITLES = args.short_titles
    TEST_WINDOW = args.test_window
    TEST_REWARD_YLIM = tuple(args.test_reward_ylim) if args.test_reward_ylim else None
    if args.q_fix:
        WHERE['fed-qlearning'], TEST_WHERE['fed-qlearning'] = 'training-q-fix', 'tests-q-fix'

    # ---- leave methods out: every graph loops over LABEL (here and in the reused v21 modules) ----
    for key in args.drop:
        LABEL.pop(key)
        COLOR.pop(key)
        for mod in (rep.tr, rep.tt.tr):
            mod.LABEL.pop(key, None)
            mod.COLOR.pop(key, None)
    rep.tt.METHODS = [m for m in rep.tt.METHODS if m not in args.drop]
    COPIED_WITH_ALL = ('13_convergence_panels.png', '11_load_effect.png')   # copied images still show every method
    G = {'training': args.out / '1-training', 'testing': args.out / '2-testing', 'milan': args.out / '3-milan',
         'summary': args.out / '4-summary'}
    for g in G.values():
        g.mkdir(parents=True, exist_ok=True)
    fn = {'training': training, 'testing': testing, 'milan': milan}
    for part in args.parts:
        print('made', part, fn[part](G[part]), flush=True)
        if args.drop:   # copied finished images would still show the dropped methods: leave them out
            for name in COPIED_WITH_ALL:
                (G[part] / name).unlink(missing_ok=True)
    if args.summary.exists():
        shutil.copy(args.summary, G['summary'] / '01_summary_all.png')
    pages = [p for k in ('training', 'testing', 'milan', 'summary') for p in sorted(G[k].glob('*.png'))]
    rep.pdf(pages, args.out / 'all_graphs.pdf')
    print(f'all_graphs.pdf: {len(pages)} pages')

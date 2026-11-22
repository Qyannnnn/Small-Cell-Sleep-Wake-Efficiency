"""Report graph set (user, 20 Nov 2026): exactly these graphs, nothing else, from the latest v21 run.

1-training (x = training episode, Always ACTIVE replay as the baseline line except on the reward):
  01 reward (agents only), 02 reward split (bars, last 50 episodes = converged part), 03 SBS energy efficiency (kbit/J),
  04 total power consumption of the 5 SBSs (W), 05 served SINR (dB, with the SINR class lines)
2-testing (x = test seed, the 150 main test seeds with a random load 0.1-1 each; user 21 Nov 2026):
  01 reward (agents only), 02 reward split (bars, all 150 test seeds), 03 SBS energy efficiency (kbit/J),
  04 SBS power consumption (% of Always ACTIVE), 05 served SINR (dB, with the SINR class lines)
Both parts also get 06-10 = one graph per weighted reward term (user, 20 Nov 2026): energy (E), throughput (R),
packet loss (L), delay (D), switching (C), signed points per SBS per step (the five add up to the reward graph);
agents only like the reward graph; y ticks every 50 except switching (about 0 to -25, automatic ticks).
Units (user, 20 Nov 2026): power = total of the 5 SBSs (5 x the per-SBS mean the other scripts plot), EE in kbit/J
(= 1000 x Mbit/J; EE = all bits delivered / all SBS energy, the same value either way). % of Always ACTIVE is the same
for per-SBS and total power.
plus all_graphs.pdf = the 10 graphs in this order, one per page.

3-milan (user, 22 Nov 2026): the Milan week (real traffic, 1008 episodes), 01 reward, 02 reward split, 03 EE,
  04 power (% of Always ACTIVE), 05 served SINR; bold line = 7-slot centred moving average.
Always ACTIVE in the test parts (user, 22 Nov 2026): the test / Milan reward graphs now show it too, and both get a
packet drop graph (with the 5% QoS line) and a reward gain over Always ACTIVE graph (2-testing 12-13, 3-milan 06-07).
Main test set = 150 seeds with a RANDOM load 0.1-1 (user, 21 Nov 2026; was fixed load 0.5 on 20 Nov);
2-testing/11 = power on the fixed-load 0.5 set (extra).

Style (user, 20 Nov 2026: "smoothen a bit, real result at the back"): faint thin line = the real value (mean of the 5
trained models per training episode / test seed); bold line = its moving average (training 25 episodes trailing,
test 11 seeds centred). NO model band, NO warm-up shading (user: no shade).

Usage: python3 plot-v21-report.py --ts 20261119-1449 --out results/v21q2-report-graphs_<ts>"""
import argparse
import functools
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

HERE = Path(__file__).resolve().parent
R = HERE / 'results'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Two separate copies of the graph functions: one keeps the training settings (x = training episode, warm-up shading,
# trailing average), the test-graph module brings its own copy switched to test seeds.
tr = load('tr_train', HERE / 'plot-v21-training.py')
tt = load('tt', HERE / 'plot-v21-tests.py')
N_SBS = 5  # per_episode keeps only episodes where all 5 SBSs finished


# ---- moving-average windows of the bold line (user, 20 Nov 2026: "smoothen a bit, real result at the back") ----
# Training: 25 episodes, trailing (as v9). Test seeds: 11 seeds, centred (seeds are separate scenarios, no time order).
TRAIN_WINDOW, TEST_WINDOW = 25, 11


# ---- one line graph: faint real line + bold moving average, nothing shaded ----
# Per x (training episode / test seed): y = mean of the 5 trained models (real value) = faint thin line at the back.
# Bold line = moving average of that same y. No model band, no warm-up shading. Always ACTIVE = dashed, same treatment.
# pct: 100 x (mean of the models) / (mean of Always ACTIVE) on the same x, against a dashed 100% line.
# key 'ee_kbit_per_j': per x, ALL bits delivered by the 5 models / ALL their SBS energy (ratio of sums, as the tables).
# A plain mean of the 5 per-model EE values is pulled up by a model that sleeps a lot in that episode (tiny energy ->
# huge EE) and makes the line jump.
# warmup (training only): the forced-ACTIVE warm-up episodes 0..warmup-1 of DDQN and Q-learning get their own moving
# average, so the bold line does not draw a slow fake slope across the sudden change when the warm-up ends.
WARMUP_METHODS = ('fed-ddqn', 'ind-ddqn', 'fed-qlearning')


# gain (user, 22 Nov 2026): y = agent minus Always ACTIVE on the same x, against a dashed 0 line. Every curve follows
# the traffic (more traffic = more throughput points), so the gain shows only what the agent adds over never sleeping.
# qos: dotted red line at this value (packet drop graphs: the 5% QoS limit).
def line_figure(runs, key, ylabel, title, fname, out, xlabel, window, centered, warmup=0,
                pct=False, gain=False, qos=None, classes=False, ylim=None, ystep=None):
    def column(method, col, n):
        return [df[col].reindex(np.arange(n)).to_numpy(float) for (m, _), df in sorted(runs.items()) if m == method]

    def mean_of(method, n):
        if key == 'ee_kbit_per_j':
            bits = np.nansum(column(method, 'delivered', n), axis=0) * tr.PACKET_BITS
            return bits / np.nansum(column(method, 'energy_j', n), axis=0) / 1e3
        return np.nanmean(column(method, key, n), axis=0)

    def bold(method, y):
        cut = warmup if method in WARMUP_METHODS else 0
        parts = [y[:cut], y[cut:]] if cut else [y]
        return np.concatenate([tr._pem.smooth(p, window, centered) for p in parts if len(p)])

    n = min(int(df.index.max()) + 1 for df in runs.values())
    x = np.arange(n)
    aa = mean_of('always-active', n) if any(m == 'always-active' for m, _ in runs) else None
    fig, ax = plt.subplots(figsize=(10, 5.2))

    # ---- one faint + one bold line per method ----
    for m in tr.LABEL:
        if not any(mm == m for mm, _ in runs) or ((pct or gain) and m == 'always-active'):
            continue
        y = mean_of(m, n)
        if pct:
            y = 100 * y / aa
        if gain:
            y = y - aa
        is_aa = m == 'always-active'
        ax.plot(x, y, lw=0.8, alpha=0.3, color=tr.COLOR[m], zorder=2)
        ax.plot(x, bold(m, y), lw=2, ls='--' if is_aa else '-', color=tr.COLOR[m],
                label=tr.LABEL[m], zorder=4 if is_aa else 3)

    # ---- reference lines: 100% of Always ACTIVE, SINR classes ----
    if pct:
        ax.axhline(100, color=tr.COLOR['always-active'], ls='--', lw=2, label='Always ACTIVE')
    if gain:
        ax.axhline(0, color=tr.COLOR['always-active'], ls='--', lw=2, label='Always ACTIVE (0 = no gain)')
    if qos is not None:
        ax.axhline(qos, color='red', ls=':', lw=1.5, label=f'QoS limit {qos:g}%')
    if classes:  # SINR classes (supervisor): Excellent >= 20, Good 13-20, Fair 0-13, Poor < 0 dB
        for yv, lab in tr.SINR_CLASSES:
            ax.axhline(yv, color='red', ls=':', lw=1.2)
            ax.text(1.0, yv, f' {lab}', color='red', va='bottom', fontsize=8, transform=ax.get_yaxis_transform())
        ax.text(1.0, 0, ' Poor', color='red', va='top', fontsize=8, transform=ax.get_yaxis_transform())

    # ---- axes ----
    if ylim:
        ax.set_ylim(*ylim)
    if ystep:
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(ystep))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8, loc='best')
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)
    return fname


train_figure = functools.partial(line_figure, xlabel='Training episode', window=TRAIN_WINDOW, centered=False,
                                 warmup=tr.WARMUP)
test_figure = functools.partial(line_figure, xlabel='Test seed', window=TEST_WINDOW, centered=True)

# One graph per reward term: (column, name, file, y tick step). Ticks every 50 (user, 20 Nov 2026: at 100 some term
# graphs had only 2-3 ticks); switching is tiny (0 to about -25), so it keeps automatic ticks.
TERM_GRAPHS = [('r_energy', 'Energy (E)', '06_term_energy.png', 50),
               ('r_throughput', 'Throughput (R)', '07_term_throughput.png', 50),
               ('r_loss', 'Packet loss (L)', '08_term_packet_loss.png', 50),
               ('r_delay', 'Delay (D)', '09_term_delay.png', 50),
               ('r_switching', 'Switching (C)', '10_term_switching.png', None)]


# ---- the five reward-term graphs of one part (training or testing) ----
# plot = train_figure or test_figure (below).
def term_graphs(plot, agents, out, title_prefix, tag=''):
    suffix = f' ({tag})' if tag else ''
    return [plot(agents, key, f'{name} term (points per SBS per step)', f'{title_prefix}: {name}{suffix}',
                 fname, out, ystep=step)
            for key, name, fname, step in TERM_GRAPHS]


# ---- report units: total power of the 5 SBSs and EE in kbit/J (user, 20 Nov 2026) ----
def report_units(runs):
    for df in runs.values():
        df['power_total_w'] = df['power_w'] * N_SBS
        df['ee_kbit_per_j'] = df['ee_mbit_per_j'] * 1000
    return runs


# ---- training: 5 graphs ----
# runs = the 4 agents x 5 seeds + the Always ACTIVE replay of the same training episodes (same seed = same traffic).
# The reward graph gets the agents only (user: "reward, no need baseline"); every other graph shows Always ACTIVE.
def training(final_dir, baseline_dir, out):
    runs = {}
    for p in sorted(d for d in (final_dir / 'training').glob('*-seed*') if d.is_dir()):
        m, s = p.name.rsplit('-seed', 1)
        runs[(m, s)] = tr.per_episode(p)
    for p in sorted(d for d in baseline_dir.glob('always-active-seed*') if d.is_dir()):
        runs[('always-active', p.name.rsplit('-seed', 1)[1])] = tr.per_episode(p)
    runs = report_units(runs)
    agents = {k: v for k, v in runs.items() if k[0] != 'always-active'}
    n = min(len(df) for df in agents.values())

    # Reward and EE: y ticks every 100 (user, 20 Nov 2026); the other graphs keep their own ticks.
    return [train_figure(agents, 'reward', 'Reward (points per SBS per step)', 'Training reward', '01_reward.png', out,
                         ystep=100),
            tr.reward_split(runs, out, {f'last 50 training episodes ({n - 50}-{n - 1}, converged)': (n - 50, n - 1)},
                            fname='02_reward_split.png'),
            train_figure(runs, 'ee_kbit_per_j', 'SBS EE (kbit/J)', 'SBS energy efficiency', '03_ee.png', out, ystep=100),
            train_figure(runs, 'power_total_w', 'Total power consumption of the 5 SBSs (W)', 'SBS power consumption',
                         '04_power.png', out),
            train_figure(runs, 'served_sinr_db', 'Served SINR (dB)', 'Served SINR', '05_sinr.png', out,
                         classes=True, ylim=(-3, 30)),
            *term_graphs(train_figure, agents, out, 'Training reward term')]


# ---- testing: graphs on the main test set = 150 seeds with a RANDOM load 0.1-1 each ----
# User, 21 Nov 2026 (replaces fixed load 0.5 of 20 Nov): main test = the 150 test seeds with a random load 0.1-1 each,
# as in training. One 128 ms episode per seed; Always ACTIVE ran the same seeds. Power is % of Always ACTIVE on the
# same seeds (dashed 100% line). Extra 11: power on the fixed-load 0.5 test set (the 20 Nov main test).
def read_test_set(folder, seeds):
    tt.tr.XLABEL, tt.tr.WARMUP = 'Test seed', 0
    # Always ACTIVE is one table stored under every seed; report_units always recomputes from the original columns,
    # so converting the same table more than once gives the same values.
    return report_units(tt.read_set(tt.plain(R / folder / 'evaluation'), seeds))


def testing(ts, seeds, out, name='v21'):
    runs = read_test_set(f'test-seeds-{name}_{ts}', seeds)
    agents = {k: v for k, v in runs.items() if k[0] != 'always-active'}
    n = min(len(df) for df in runs.values())
    tag = f'{n} test seeds, random load 0.1-1'

    fix = read_test_set(f'test-seeds-{name}-load0.5_{ts}', seeds)
    fix_tag = f'{min(len(df) for df in fix.values())} test seeds, load 0.5'

    # Reward with Always ACTIVE (user, 22 Nov 2026: in testing the question is "better than never sleeping?").
    return [test_figure(runs, 'reward', 'Reward (points per SBS per step)', f'Test reward ({tag})', '01_reward.png',
                        out, ystep=100),
            tt.tr.reward_split(runs, out, {f'all {tag}': (0, n - 1)}, fname='02_reward_split.png'),
            test_figure(runs, 'ee_kbit_per_j', 'SBS EE (kbit/J)', f'SBS energy efficiency ({tag})', '03_ee.png', out,
                        ystep=100),
            test_figure(runs, 'power_w', 'SBS power consumption (% of Always ACTIVE)',
                        f'SBS power consumption vs Always ACTIVE ({tag})', '04_power_pct.png', out, pct=True),
            test_figure(runs, 'served_sinr_db', 'Served SINR (dB)', f'Served SINR ({tag})', '05_sinr.png', out,
                        classes=True, ylim=(-3, 30)),
            *term_graphs(test_figure, agents, out, 'Test reward term', tag),
            test_figure(fix, 'power_w', 'SBS power consumption (% of Always ACTIVE)',
                        f'SBS power consumption vs Always ACTIVE ({fix_tag})', '11_power_pct_load0.5.png', out,
                        pct=True),
            *baseline_graphs(test_figure, runs, out, tag, '12')]


# ---- packet drop and reward gain over Always ACTIVE (user, 22 Nov 2026) ----
# Drop with Always ACTIVE and the 5% QoS line = the cost of the power saving. Gain = agent reward minus Always ACTIVE
# reward on the same episode (dashed 0 line), without the traffic shape every reward curve shares.
def baseline_graphs(plot, runs, out, tag, first):
    nr = int(first)
    return [plot(runs, 'drop_pct', 'Packet drop (%)', f'Packet drop ({tag})', f'{nr:02d}_packet_drop.png', out,
                 qos=5),
            plot(runs, 'reward', 'Reward gain over Always ACTIVE (points per SBS per step)',
                 f'Reward gain over Always ACTIVE ({tag})', f'{nr + 1:02d}_reward_gain.png', out, gain=True)]


# ---- Milan week: real traffic, 7 days x 144 ten-minute slots = 1008 test episodes (user, 22 Nov 2026) ----
# Same five graphs as the main test (reward, reward split, EE, power % of Always ACTIVE, served SINR). x = Milan
# episode in time order (day x 144 + slot); bold line = 7-slot centred moving average, as plot-v21-tests.py's Milan graphs.
MILAN_WINDOW = 7
milan_figure = functools.partial(line_figure, xlabel='Milan episode (10-minute slot, 4-10 Nov 2013)',
                                 window=MILAN_WINDOW, centered=True)


def milan_part(final_dir, seeds, out):
    tt.tr.XLABEL, tt.tr.WARMUP = 'Milan episode', 0
    runs = report_units(tt.read_set(tt.milan(final_dir / 'evaluation'), seeds))
    agents = {k: v for k, v in runs.items() if k[0] != 'always-active'}
    n = min(len(df) for df in runs.values())
    tag = f'Milan week, {n} episodes'

    return [milan_figure(runs, 'reward', 'Reward (points per SBS per step)', f'Test reward ({tag})', '01_reward.png',
                         out, ystep=100),
            tt.tr.reward_split(runs, out, {f'all {tag}': (0, n - 1)}, fname='02_reward_split.png'),
            milan_figure(runs, 'ee_kbit_per_j', 'SBS EE (kbit/J)', f'SBS energy efficiency ({tag})', '03_ee.png', out),
            milan_figure(runs, 'power_w', 'SBS power consumption (% of Always ACTIVE)',
                         f'SBS power consumption vs Always ACTIVE ({tag})', '04_power_pct.png', out, pct=True),
            milan_figure(runs, 'served_sinr_db', 'Served SINR (dB)', f'Served SINR ({tag})', '05_sinr.png', out,
                         classes=True, ylim=(-3, 30)),
            *baseline_graphs(milan_figure, runs, out, tag, '06')]


# ---- one PDF with all graphs, one per page, in the order above ----
def pdf(pages, path):
    with PdfPages(path) as doc:
        for png in pages:
            img = plt.imread(png)
            h, w = img.shape[:2]
            fig = plt.figure(figsize=(11, 11 * h / w))
            fig.add_axes([0, 0, 1, 1]).imshow(img)
            fig.axes[0].axis('off')
            doc.savefig(fig)
            plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ts', required=True, help='Time stamp of the v21 run folders (latest: 20261119-1449)')
    ap.add_argument('--seeds', nargs='+', default=['13', '10013', '20013', '30013', '40013'])
    ap.add_argument('--out', type=Path, required=True)
    # v21q4 (21 Nov 2026): the Q-learning rerun has its own folder names (run-v21.py --name / --final-name).
    ap.add_argument('--name', default='v21', help='Folders test-seeds-<name>[-load0.5]_<ts>, training-baseline-<name>_<ts>')
    ap.add_argument('--final-name', default='final-v21-sinr-reward', help='Final run folder <final-name>_<ts>')
    args = ap.parse_args()

    # ---- folders: the Always ACTIVE training replay must be complete ----
    final_dir = R / f'{args.final_name}_{args.ts}'
    baseline_dir = R / f'training-baseline-{args.name}_{args.ts}'
    if not (baseline_dir / 'check.txt').exists():
        raise SystemExit(f'{baseline_dir} has no check.txt: the Always ACTIVE replay is not complete')
    G1, G2, G3 = args.out / '1-training', args.out / '2-testing', args.out / '3-milan'
    for g in (G1, G2, G3):
        g.mkdir(parents=True, exist_ok=True)

    # ---- graphs, then the PDF ----
    made = ([G1 / f for f in training(final_dir, baseline_dir, G1)]
            + [G2 / f for f in testing(args.ts, args.seeds, G2, args.name)]
            + [G3 / f for f in milan_part(final_dir, args.seeds, G3)])
    pdf(made, args.out / 'all_graphs.pdf')
    print('\n'.join(str(p.relative_to(args.out)) for p in made))
    print('all_graphs.pdf')

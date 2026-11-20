"""Report graph set (user, 20 Nov 2026): exactly these graphs, nothing else, from the latest v21 run.

1-training (x = training episode, Always ACTIVE replay as the baseline line except on the reward):
  01 reward (agents only), 02 reward split (bars, last 50 episodes = converged part), 03 SBS energy efficiency (kbit/J),
  04 total power consumption of the 5 SBSs (W), 05 served SINR (dB, with the SINR class lines)
2-testing (x = test seed, the 150 main test seeds with a random load 0.1-1 each):
  01 reward (agents only), 02 reward split (bars, all 150 test seeds), 03 SBS energy efficiency (kbit/J),
  04 SBS power consumption (% of Always ACTIVE), 05 served SINR (dB, with the SINR class lines)
Both parts also get 06-10 = one graph per weighted reward term (user, 20 Nov 2026): energy (E), throughput (R),
packet loss (L), delay (D), switching (C), signed points per SBS per step (the five add up to the reward graph);
agents only like the reward graph; y ticks every 50 except switching (about 0 to -25, automatic ticks).
Units (user, 20 Nov 2026): power = total of the 5 SBSs (5 x the per-SBS mean the other scripts plot), EE in kbit/J
(= 1000 x Mbit/J; EE = all bits delivered / all SBS energy, the same value either way). % of Always ACTIVE is the same
for per-SBS and total power.
plus all_graphs.pdf = the 10 graphs in this order, one per page.

Training style as the earlier v21 graphs (plot-v21-training.py): bold = 25-episode trailing moving average of the mean of
the 5 trained models, band = lowest to highest model. Test line graphs in the v9 look (user, 20 Nov 2026): faint = each
test seed (mean of the 5 models), bold = centred 25-seed moving average, no model band (test_figure).

Usage: python3 plot-v21-report.py --ts 20261119-1449 --out results/v21q2-report-graphs_<ts>"""
import argparse
import functools
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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

# One graph per reward term: (column, name, file, y tick step). Ticks every 50 (user, 20 Nov 2026: at 100 some term
# graphs had only 2-3 ticks); switching is tiny (0 to about -25), so it keeps automatic ticks.
TERM_GRAPHS = [('r_energy', 'Energy (E)', '06_term_energy.png', 50),
               ('r_throughput', 'Throughput (R)', '07_term_throughput.png', 50),
               ('r_loss', 'Packet loss (L)', '08_term_packet_loss.png', 50),
               ('r_delay', 'Delay (D)', '09_term_delay.png', 50),
               ('r_switching', 'Switching (C)', '10_term_switching.png', None)]


# ---- the five reward-term graphs of one part (training or testing) ----
# plot = the line-graph function of that part (training: tr.figure with seed band; testing: test_figure, v9 look).
def term_graphs(plot, agents, out, title_prefix, tag=''):
    suffix = f' ({tag})' if tag else ''
    return [plot(agents, key, f'{name} term (points per SBS per step)', f'{title_prefix}: {name}{suffix}',
                 fname, out, ystep=step)
            for key, name, fname, step in TERM_GRAPHS]


# ---- one TEST graph in the v9 look (user, 20 Nov 2026) ----
# Test seeds are independent scenarios (own random load and traffic), so there is no trend along the x-axis. Per seed:
# faint line = mean of the 5 trained models; bold = centred 25-seed moving average of it, for readability. No model
# band (the min-max over the 5 models goes in the results tables). pct: per seed, 100 x mean of the models / Always
# ACTIVE on the same seed, shown against the dashed 100% line.
TEST_WINDOW = 25


def test_figure(runs, key, ylabel, title, fname, out, pct=False, classes=False, ylim=None, ystep=None):
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    smooth = functools.partial(tt.pem.smooth, window=TEST_WINDOW, centered=True)
    aa = next((df[key] for (m, _), df in runs.items() if m == 'always-active'), None)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for m in tr.LABEL:
        rows = [df[key] for (mm, _), df in sorted(runs.items()) if mm == m]
        if not rows or (pct and m == 'always-active'):
            continue
        n = min(len(r) for r in rows)
        x = np.arange(n)
        y = np.nanmean([r.reindex(x).to_numpy(float) for r in rows], axis=0)
        if pct:
            y = 100 * y / aa.reindex(x).to_numpy(float)
        is_aa = m == 'always-active'
        color = tr.COLOR[m]
        ax.plot(x, y, lw=0.8, alpha=0.3, color=color, zorder=2)
        ax.plot(x, smooth(y), lw=2, ls='--' if is_aa else '-', color=color, label=tr.LABEL[m], zorder=4 if is_aa else 3)
    if pct:
        ax.axhline(100, color=tr.COLOR['always-active'], ls='--', lw=2, label='Always ACTIVE')
    if classes:  # SINR classes (supervisor): Excellent >= 20, Good 13-20, Fair 0-13, Poor < 0 dB
        for yv, lab in tr.SINR_CLASSES:
            ax.axhline(yv, color='red', ls=':', lw=1.2)
            ax.text(1.0, yv, f' {lab}', color='red', va='bottom', fontsize=8, transform=ax.get_yaxis_transform())
        ax.text(1.0, 0, ' Poor', color='red', va='top', fontsize=8, transform=ax.get_yaxis_transform())
    if ylim:
        ax.set_ylim(*ylim)
    if ystep:
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(ystep))
    ax.set_xlabel('Test seed')
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8, loc='best')
    fig.text(0.5, 0.005, f'Faint = each test seed (mean of the 5 trained models); bold = {TEST_WINDOW}-seed moving average',
             ha='center', fontsize=8, color='#555555')
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)
    return fname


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
    return [tr.figure(agents, 'reward', 'Reward (points per SBS per step)', 'Training reward', '01_reward.png', out, ystep=100),
            tr.reward_split(runs, out, {f'last 50 training episodes ({n - 50}-{n - 1}, converged)': (n - 50, n - 1)},
                            fname='02_reward_split.png'),
            tr.figure(runs, 'ee_kbit_per_j', 'SBS EE (kbit/J)', 'SBS energy efficiency', '03_ee.png', out, ystep=100),
            tr.figure(runs, 'power_total_w', 'Total power consumption of the 5 SBSs (W)', 'SBS power consumption',
                      '04_power.png', out),
            tr.figure(runs, 'served_sinr_db', 'Served SINR (dB)', 'Served SINR', '05_sinr.png', out,
                      classes=True, ylim=(-3, 30)),
            *term_graphs(tr.figure, agents, out, 'Training reward term')]


# ---- testing: 5 graphs on the main test set ----
# 150 test seeds, one 128 ms episode each, random load 0.1-1 per seed; Always ACTIVE ran the same seeds.
# Power is shown as % of Always ACTIVE on the same seeds (user), so its baseline is the dashed 100% line.
def testing(ts, seeds, out):
    t = tt.tr
    t.XLABEL, t.WARMUP = 'Test seed', 0
    t.smooth = functools.partial(tt.pem.smooth, window=11, centered=True)
    runs = tt.read_set(tt.plain(R / f'test-seeds-v21_{ts}' / 'evaluation'), seeds)
    # Always ACTIVE is one table stored under every seed; report_units always recomputes from the original columns,
    # so converting the same table more than once gives the same values.
    runs = report_units(runs)
    agents = {k: v for k, v in runs.items() if k[0] != 'always-active'}
    n = min(len(df) for df in runs.values())
    tag = f'{n} test seeds, random load 0.1-1'

    # Line graphs in the v9 look (test_figure: faint per seed + bold 25-seed average, no model band).
    return [test_figure(agents, 'reward', 'Reward (points per SBS per step)', f'Test reward ({tag})', '01_reward.png', out,
                        ystep=100),
            t.reward_split(runs, out, {f'all {tag}': (0, n - 1)}, fname='02_reward_split.png'),
            test_figure(runs, 'ee_kbit_per_j', 'SBS EE (kbit/J)', f'SBS energy efficiency ({tag})', '03_ee.png', out,
                        ystep=100),
            test_figure(runs, 'power_w', 'SBS power consumption (% of Always ACTIVE)',
                        f'SBS power consumption vs Always ACTIVE ({tag})', '04_power_pct.png', out, pct=True),
            test_figure(runs, 'served_sinr_db', 'Served SINR (dB)', f'Served SINR ({tag})', '05_sinr.png', out,
                        classes=True, ylim=(-3, 30)),
            *term_graphs(test_figure, agents, out, 'Test reward term', tag)]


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
    args = ap.parse_args()

    # ---- folders: the Always ACTIVE training replay must be complete ----
    final_dir = R / f'final-v21-sinr-reward_{args.ts}'
    baseline_dir = R / f'training-baseline-v21_{args.ts}'
    if not (baseline_dir / 'check.txt').exists():
        raise SystemExit(f'{baseline_dir} has no check.txt: the Always ACTIVE replay is not complete')
    G1, G2 = args.out / '1-training', args.out / '2-testing'
    G1.mkdir(parents=True, exist_ok=True)
    G2.mkdir(parents=True, exist_ok=True)

    # ---- graphs, then the PDF ----
    made = [G1 / f for f in training(final_dir, baseline_dir, G1)] + [G2 / f for f in testing(args.ts, args.seeds, G2)]
    pdf(made, args.out / 'all_graphs.pdf')
    print('\n'.join(str(p.relative_to(args.out)) for p in made))
    print('all_graphs.pdf')

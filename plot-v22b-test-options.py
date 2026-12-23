"""Test-graph options over the 150 test seeds (27 Nov 2026; user: "to make test seed flat ..." -> "do running mean,
wider moving average and one load only graph for me to see").
The curves jump from seed to seed because every test seed has its own random traffic; these are three honest ways
to make them readable. Same data, look and methods as the v22 report set (plot-v22b-report.py, PPO = PPO + VN):
  A-running-mean      merged loads (each seed = mean of loads 0.3 / 0.5 / 1.0); bold line = cumulative mean over
                      test seeds 0..k, so it settles at each method's overall test mean;
  B-moving-average-31 merged loads; bold line = 31-seed centred moving average (the report uses 11);
  C-one-load/loadX    one fixed load only (0.3, 0.5 and 1.0 each drawn, nothing chosen), 11-seed moving average as
                      in the report.
Faint thin line = the real value per test seed (mean of the 5 trained models) in every option.
Usage: .venv/bin/python plot-v22b-test-options.py --out results/v22b-test-graph-options_<YYYYMMDD-HHMM>
"""
import argparse
import functools
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v22 = load('v22', HERE / 'plot-v22b-report.py')   # data reading + PPO + VN folders (use_fix('vn'))
rep = v22.rep                                       # plot-v21-report.py: line_figure, pdf
MOVING_AVERAGE = rep.tr._pem.smooth


# ---- bold-line options ----
# Running mean: y_k = mean of the real values at test seeds 0..k (NaN-safe); window / centred are ignored.

def cumulative_mean(y, window=None, centered=None):
    y = np.asarray(y, float)
    ok = ~np.isnan(y)
    return np.cumsum(np.where(ok, y, 0)) / np.maximum(1, np.cumsum(ok))


# ---- the six graphs of one option ----

def six_graphs(runs, out, tag, plot):
    out.mkdir(parents=True, exist_ok=True)
    return [plot(runs, 'reward', 'Reward (points per SBS per step)', f'Test reward ({tag})', '01_reward.png', out,
                 ystep=100),
            plot(runs, 'ee_kbit_per_j', 'SBS EE (kbit/J)', f'SBS energy efficiency ({tag})', '02_ee.png', out,
                 ystep=100),
            plot(runs, 'power_w', 'SBS power consumption (% of Always ACTIVE)',
                 f'SBS power vs Always ACTIVE ({tag})', '03_power_pct.png', out, pct=True),
            plot(runs, 'drop_pct', 'Packet drop (%)', f'Packet drop ({tag})', '04_packet_drop.png', out, qos=5),
            plot(runs, 'user_sinr_db', v22.SINR_LABEL, f'User downlink SINR ({tag})', '05_sinr.png', out,
                 classes=True, ylim=(-3, 30)),
            plot(runs, 'reward', 'Reward gain over Always ACTIVE (points per SBS per step)',
                 f'Reward gain over Always ACTIVE ({tag})', '06_reward_gain.png', out, gain=True)]


# ---- main ----

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    v22.use_fix('vn')

    loads = {l: v22.read_test_set([(f'load{l}/{{n}}', 0)]) for l in ('0.3', '0.5', '1.0')}
    merged = v22.by_seed(list(loads.values()))
    merged_tag = '150 test seeds, mean of loads 0.3 / 0.5 / 1.0'
    figure = functools.partial(rep.line_figure, xlabel='Test seed')
    pages = []

    # A: running (cumulative) mean - swap the smoothing function only while drawing these graphs
    rep.tr._pem.smooth = cumulative_mean
    out = args.out / 'A-running-mean'
    made = six_graphs(merged, out, f'{merged_tag}; bold = running mean', functools.partial(figure, window=1,
                                                                                            centered=False))
    rep.tr._pem.smooth = MOVING_AVERAGE
    pages += [out / f for f in made]
    print('A-running-mean', made, flush=True)

    # B: wider moving average, 31 seeds centred
    out = args.out / 'B-moving-average-31'
    made = six_graphs(merged, out, f'{merged_tag}; bold = 31-seed moving average',
                      functools.partial(figure, window=31, centered=True))
    pages += [out / f for f in made]
    print('B-moving-average-31', made, flush=True)

    # C: one load only, every load drawn, 11-seed moving average as in the report
    for l, runs in loads.items():
        out = args.out / 'C-one-load' / f'load{l}'
        made = six_graphs(runs, out, f'150 test seeds, load {l} only; bold = 11-seed moving average',
                          functools.partial(figure, window=rep.TEST_WINDOW, centered=True))
        pages += [out / f for f in made]
        print(f'C-one-load/load{l}', made, flush=True)

    rep.pdf(pages, args.out / 'all_options.pdf')
    print(f'all_options.pdf: {len(pages)} pages')

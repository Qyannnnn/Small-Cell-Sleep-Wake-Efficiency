"""Chapter 4 test graphs and numbers (Section 4.2.2: Figures 4.7-4.11, Tables 4.2-4.4).

Rebuilt on 23 Dec 2026 from the commands that drew results/ch4-testing-graphs_20261217 on 17-18 Dec (the script
itself had been kept outside the project). Same data, same look; the only change is that EE is drawn in Mbit/J
(user, 23 Dec: Mbit/J everywhere, like the training graphs) instead of kbit/J.

Test set: the three federated methods (PPO = value normalisation, Q-learning = the re-tuned run in training-q-fix)
and Always ACTIVE on the 150 unseen test seeds (simulator seed 91000 + k) at load 0.3, the final model of every
training seed. x = test seed; bold line = mean of the 5 trained models; band = lowest to highest model; every line
is a centred 25-seed moving average; Always ACTIVE dashed.

Files: 01_reward, 02_reward_split, 03_power_pct, 04_ee (Mbit/J), 05_sinr (per-user downlink SINR on the serving
link, with the SINR classes), 06_packet_drop, 07_reward_gain, test_stats.txt.
Usage: .venv/bin/python plot-ch4-tests.py --out results/<folder>
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_spec = importlib.util.spec_from_file_location('opts', HERE / 'plot-v22b-test-options.py')
_o = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_o)
v22, rep = _o.v22, _o.rep
v22.use_fix('vn')                                                    # PPO = value normalisation run
v22.WHERE['fed-qlearning'], v22.TEST_WHERE['fed-qlearning'] = 'training-q-fix', 'tests-q-fix'
for key in ('ind-ddqn', 'ind-ppo'):                                  # only the federated methods are tested
    v22.LABEL.pop(key, None)
    v22.COLOR.pop(key, None)
    for mod in (rep.tr, rep.tt.tr):
        mod.LABEL.pop(key, None)
        mod.COLOR.pop(key, None)
rep.tt.METHODS = [m for m in rep.tt.METHODS if m not in ('ind-ddqn', 'ind-ppo')]
tr = rep.tr

WINDOW = 25
METHODS = ['fed-ppo', 'fed-ddqn', 'fed-qlearning', 'always-active']


def smooth(y):
    return tr._pem.smooth(y, WINDOW, True)


def band_figures(t, out):
    n = min(int(df.index.max()) + 1 for df in t.values())
    x = np.arange(n)

    def models(m, col):
        return [df[col].reindex(x).to_numpy(float) for (mm, _), df in sorted(t.items()) if mm == m]

    def series(m, key):
        if key == 'ee_mbit_per_j':
            return [d * 12000 / e / 1e6 for d, e in zip(models(m, 'delivered'), models(m, 'energy_j'))]
        return models(m, key)

    aa_power = np.nanmean(models('always-active', 'power_w'), 0)

    def draw(key, ylabel, title, fname, pct=False, classes=False, ylim=None, ystep=None):
        fig, ax = plt.subplots(figsize=(10, 5.2))
        for m in METHODS:
            if m == 'always-active':
                if pct:
                    ax.axhline(100, color=tr.COLOR[m], ls='--', lw=2, label=tr.LABEL[m])
                else:
                    ax.plot(x, smooth(np.nanmean(series(m, key), 0)), color=tr.COLOR[m], ls='--', lw=2,
                            label=tr.LABEL[m], zorder=4)
                continue
            ys = series(m, key)
            if pct:
                ys = [100 * y / aa_power for y in ys]
            sm = np.array([smooth(y) for y in ys])
            ax.fill_between(x, sm.min(0), sm.max(0), color=tr.COLOR[m], alpha=.2, lw=0)
            ax.plot(x, smooth(np.nanmean(ys, 0)), color=tr.COLOR[m], lw=2, label=tr.LABEL[m], zorder=3)
        if classes:
            for yv, lab in [(20, 'Excellent'), (13, 'Good'), (0, 'Fair')]:
                ax.axhline(yv, color='red', ls=':', lw=1)
                ax.text(1.0, yv, f' {lab}', color='red', va='bottom', fontsize=8, transform=ax.get_yaxis_transform())
        if ylim:
            ax.set_ylim(*ylim)
        if ystep:
            ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(ystep))
        ax.set_xlabel('Test seed')
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8, loc='best')
        fig.tight_layout()
        fig.savefig(out / fname, dpi=150)
        plt.close(fig)

    draw('reward', 'Reward (points per SBS per step)', 'Test reward', '01_reward.png', ylim=(-300, 500), ystep=100)
    draw('power_w', 'SBS power consumption (% of Always ACTIVE)', 'SBS power vs Always ACTIVE', '03_power_pct.png',
         pct=True)
    draw('ee_mbit_per_j', 'SBS EE (Mbit/J)', 'SBS energy efficiency', '04_ee.png', ystep=0.2)
    draw('user_sinr_db', 'User SINR (dB)', 'User downlink SINR', '05_sinr.png', classes=True, ylim=(-3, 30))
    draw('drop_pct', 'Packet drop (%)', 'Packet drop', '06_packet_drop.png')


def test_stats(t, out):
    aa = [v for (m, _), v in t.items() if m == 'always-active'][0]
    lines = ['Test at load 0.3, 150 unseen seeds. Per test seed: mean of the 5 trained models.', '',
             f"{'method':16s} {'reward mean':>11s} {'std over seeds':>14s} {'seeds > AA':>10s} {'min seed':>8s} "
             f"{'max seed':>8s} {'seeds drop>5%':>13s} {'model reward range':>18s}"]
    for m in METHODS:
        dfs = [v for (k, _), v in t.items() if k == m]
        r = pd.concat([d['reward'] for d in dfs], axis=1).mean(axis=1)
        dseed = (pd.concat([d['dropped'] for d in dfs], axis=1).sum(axis=1)
                 / pd.concat([d['delivered'] + d['dropped'] for d in dfs], axis=1).sum(axis=1) * 100)
        per_model = [d['reward'].mean() for d in dfs]
        above = (r > aa['reward']).sum() if m != 'always-active' else 0
        lines.append(f"{m:16s} {r.mean():11.1f} {r.std():14.1f} {above:10d} {r.min():8.1f} {r.max():8.1f} "
                     f"{(dseed > 5).sum():13d} {min(per_model):8.1f}..{max(per_model):6.1f}")
    lines += ['', 'Per method (mean of the 5 models over the 150 seeds): power (W and % of Always ACTIVE), energy '
              'saving %, EE Mbit/J, drop %, active %, model range of the energy saving']
    aa_w = aa['power_w'].mean()
    for m in METHODS:
        dfs = [v for (k, _), v in t.items() if k == m]
        w = [d['power_w'].mean() for d in dfs]
        save = [100 - 100 * x / aa_w for x in w]
        lines.append(f"{m:16s} {np.mean(w):6.2f} W {100 * np.mean(w) / aa_w:6.1f}%  saving {np.mean(save):5.1f}%  "
                     f"EE {np.mean([d['ee_mbit_per_j'].mean() for d in dfs]):.3f}  "
                     f"drop {np.mean([d['drop_pct'].mean() for d in dfs]):.2f}%  "
                     f"active {np.mean([d['active_pct'].mean() for d in dfs]):5.1f}%  "
                     f"saving range {min(save):.1f}-{max(save):.1f}")
    lines += ['', 'User SINR (dB) over all users and seeds: mean of per-seed values / median of per-seed values']
    for m in METHODS:
        dfs = [v for (k, _), v in t.items() if k == m]
        u = pd.concat([d['user_sinr_db'] for d in dfs], axis=1).mean(axis=1)
        lines.append(f"{m:16s} mean {u.mean():5.1f}  median {u.median():5.1f}")
    lines += ['', 'Reward split (points per SBS per step), mean of models and seeds:']
    for m in METHODS:
        dfs = [v for (k, _), v in t.items() if k == m]
        c = {x: np.mean([d[x].mean() for d in dfs]) for x in ['r_energy', 'r_throughput', 'r_loss', 'r_delay',
                                                             'r_switching']}
        lines.append(f"{m:16s} " + '  '.join(f"{x[2:]} {v:7.1f}" for x, v in c.items()) + f"  net {sum(c.values()):6.1f}")
    text = '\n'.join(lines)
    (out / 'test_stats.txt').write_text(text + '\n')
    print(text)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    t = v22.read_test_set([('load0.3/{n}', 0)])
    band_figures(t, out)
    rep.tt.tr.reward_split(t, out, {'All test seeds (load 0.3 only)': (0, 149)}, fname='02_reward_split.png')
    rep.line_figure(t, 'reward', 'Reward gain over Always ACTIVE (points per SBS per step)',
                    'Reward gain over Always ACTIVE', '07_reward_gain.png', out, xlabel='Test seed', window=WINDOW,
                    centered=True, gain=True)
    test_stats(t, out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    main(ap.parse_args().out)

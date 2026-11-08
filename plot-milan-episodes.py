"""Milan week graphs with x = episode (user graph rule: x-axis is always the episode).

Each Milan episode = one 10-minute slot of the real traffic trace, so one day = 144 episodes and the week = 1008.
v9 look: bold line = mean of the 5 seeds, centred 7-episode moving average (70 min); band = range of the seeds'
own averaged curves. The top strip shows the Milan load factor of that episode, so the lines can be read
against the traffic.

Usage: python3 plot-milan-episodes.py --final-dir results/final-v19-fixed42_20261104-1215
Writes <final-dir>/csv/milan_episode_metrics.csv and <final-dir>/graphs/22_milan_episode_*.png"""
import argparse, csv, importlib.util, warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ---- shared per-episode code ----
# The per-episode numbers come from the same function as the training graphs (plot-episode-metrics.py),
# so training, Milan and test graphs all compute SINR, drop, energy efficiency etc. the same way.
spec = importlib.util.spec_from_file_location('pem', Path(__file__).with_name('plot-episode-metrics.py'))
pem = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pem)
LABEL, COLOR = pem.LABEL, pem.COLOR
SLOTS_PER_DAY = 144
MA = 7  # moving-average window (episodes of 10 min), centred


# ---- find the Milan runs ----
# Folder names: <method>-seed<seed>-lmilan-<day> for agents, always-active-lmilan-<day> for the baseline.
# Returns (method, seed, folder, day) for every finished run (summary.json present).
def milan_runs(eval_dir):
    runs = []
    for p in sorted(eval_dir.glob('*-lmilan-*')):
        if not p.is_dir() or not (p / 'summary.json').exists():
            continue
        name, day = p.name.split('-lmilan-')
        method, seed = (name.rsplit('-seed', 1) + [''])[:2] if '-seed' in name else (name, '')
        runs.append((method, seed, p, day))
    return runs


# ---- one run -> one row per episode ----
# Adds the day, the episode number over the whole week and the Milan load factor of that slot.
# The load comes from episodes.csv (one row per SBS per episode, so the first row of each episode is used).
def run_rows(job):
    method, seed, run_dir, day, day_index = job
    loads = {}
    for r in csv.DictReader(open(run_dir / 'episodes.csv')):
        loads.setdefault(int(r['episode']), float(r['load']))
    rows = pem.per_episode((method, seed, run_dir, None))
    for r in rows:
        r['day'] = day
        r['week_episode'] = day_index * SLOTS_PER_DAY + int(r['episode'])
        r['milan_load'] = loads.get(int(r['episode']), float('nan'))
    return rows


# ---- one graph: x = episode over the week ----
# Top strip: Milan load factor per episode (grey dots). Bottom: the metric, one dot per episode per method.
# Thin vertical lines split the 7 days; the day is written above each part.
def week_figure(series, load, key, ylabel, title, fname, out, days, hline=None):
    fig, (ax0, ax) = plt.subplots(2, 1, figsize=(14, 7), sharex=True, gridspec_kw=dict(height_ratios=[1, 3.2]))
    fig.suptitle(title, fontsize=12)

    x = np.arange(len(load))
    ax0.plot(x, load, marker='o', ms=1.6, lw=.6, color='#888888')
    ax0.set_ylabel('Load factor')
    ax0.grid(alpha=.3)

    # v9 look (user chose it, 8 Nov): bold = mean of the 5 trained models, moving average over 7 episodes (70 min,
    # centred so the daily peaks stay in place); band = lowest to highest model after the same average on each
    # model's own curve. Always ACTIVE is a thick dashed grey line underneath, so it still shows when an agent
    # (Federated Q-learning) gives exactly the same values.
    for m in [m for m in LABEL if m in series]:
        y = series[m][key]
        aa = m == 'always-active'
        if not aa and len(series[m][key + '_seeds']) > 1:
            pem.band(ax, x[:len(y)], series[m][key + '_seeds'], MA, COLOR[m], centered=True)
        ax.plot(x[:len(y)], pem.smooth(y, MA, centered=True), color=COLOR[m], label=LABEL[m],
                lw=3.2 if aa else 1.6, ls='--' if aa else '-', alpha=.7 if aa else 1, zorder=2 if aa else 3)
    if hline:
        ax.axhline(hline[0], color='red', ls=':', lw=1.2, label=hline[1])

    for d in range(len(days) + 1):
        for a in (ax0, ax):
            a.axvline(d * SLOTS_PER_DAY, color='#bbbbbb', lw=.8)
    for d, day in enumerate(days):
        ax0.text((d + .5) * SLOTS_PER_DAY, .95, day, transform=ax0.get_xaxis_transform(), ha='center', va='top', fontsize=8)

    # Legend under the graph so it never covers dots.
    ax.set_xlabel('Episode (10 min each)')
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, len(load))
    ax.grid(alpha=.3)
    ax.legend(fontsize=8.5, loc='upper center', bbox_to_anchor=(.5, -.13), ncol=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)
    return fname


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--final-dir', type=Path, required=True)
    args = ap.parse_args()
    FIN = args.final_dir.resolve()

    # ---- read every Milan run (in parallel) ----
    # Days are sorted so episode 0 = 00:00 on the first day and episode 1007 = 23:50 on the last.
    # All rows are saved to csv/milan_episode_metrics.csv as the evidence behind the graphs.
    runs = milan_runs(FIN / 'evaluation')
    days = sorted({r[3] for r in runs})
    jobs = [(m, s, p, d, days.index(d)) for m, s, p, d in runs]
    with ProcessPoolExecutor(min(len(jobs), 16)) as ex:
        rows = [r for rr in ex.map(run_rows, jobs) for r in rr]
    with open(FIN / 'csv' / 'milan_episode_metrics.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- per method: one curve per trained model (seed), and their mean ----
    # Energy saving per episode = 1 - agent SBS power / always-ACTIVE SBS power in the same episode.
    # The per-seed curves (key + '_seeds', rows = seeds) give the band; the mean gives the bold line.
    # The load strip uses the always-ACTIVE run (same trace for every method).
    n = len(days) * SLOTS_PER_DAY
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r['method']][r['week_episode']].append(r)
    keys = ['sbs_power_w', 'drop_pct', 'ee_network_mbit_per_j', 'ee_mbit_per_j', 'sinr_db', 'reward_w',
            'throughput_mbps_per_sbs', 'delay_ms', 'switches_per_sbs_per_s']
    base_power = {e: float(eps[0]['sbs_power_w']) for e, eps in by.get('always-active', {}).items()}

    def value(r, k):
        if k == 'saving_pct':
            e = r['week_episode']
            return 100 * (1 - float(r['sbs_power_w']) / base_power[e]) if e in base_power else np.nan
        return float(r[k])

    series = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # an episode where every seed is NaN (e.g. SINR while all asleep)
        for m in by:
            seeds = sorted({r['seed'] for eps in by[m].values() for r in eps})
            series[m] = {}
            for k in keys + ['saving_pct']:
                per_seed = np.full((len(seeds), n), np.nan)
                for e, eps in by[m].items():
                    for r in eps:
                        per_seed[seeds.index(r['seed']), e] = value(r, k)
                series[m][k] = np.nanmean(per_seed, 0)
                series[m][k + '_seeds'] = per_seed
    load_src = by.get('always-active') or next(iter(by.values()))
    load = np.array([load_src[e][0]['milan_load'] if e in load_src else np.nan for e in range(n)])

    # ---- the graphs (short titles, units in brackets) ----
    # SBS EE is the main energy-efficiency graph; network EE uses the placeholder MBS power (not in CP2),
    # so it is an extra marked "assumed MBS power" (user decision 8 Nov 2026).
    # Energy saving leaves out Always ACTIVE (it is the 0% reference).
    G = FIN / 'graphs' / '2-milan'
    G.mkdir(parents=True, exist_ok=True)
    saving = {m: s for m, s in series.items() if m != 'always-active'}
    made = [
        week_figure(series, load, 'sbs_power_w', 'Power per SBS (W)', 'Milan: SBS power', '22_milan_episode_sbs_power.png', G, days),
        week_figure(saving, load, 'saving_pct', 'Energy saving (%)', 'Milan: energy saving vs Always ACTIVE', '22_milan_episode_energy_saving.png', G, days),
        week_figure(series, load, 'drop_pct', 'Packet drop (%)', 'Milan: packet drop', '22_milan_episode_packet_drop.png', G, days, hline=(5, 'QoS limit 5%')),
        week_figure(series, load, 'ee_network_mbit_per_j', 'Network EE (Mbit/J)', 'Milan: network EE (assumed MBS power)', '22_milan_episode_ee_network.png', G, days),
        week_figure(series, load, 'ee_mbit_per_j', 'SBS EE (Mbit/J)', 'Milan: SBS EE', '22_milan_episode_ee_sbs.png', G, days),
        week_figure(series, load, 'sinr_db', 'SINR (dB)', 'Milan: SINR', '22_milan_episode_sinr.png', G, days),
        week_figure(series, load, 'reward_w', 'Reward per step', 'Milan: reward', '22_milan_episode_reward.png', G, days),
        week_figure(series, load, 'throughput_mbps_per_sbs', 'Throughput per SBS (Mbps)', 'Milan: throughput', '22_milan_episode_throughput.png', G, days),
        week_figure(series, load, 'delay_ms', 'Delay (ms)', 'Milan: delay', '22_milan_episode_delay.png', G, days),
        week_figure(series, load, 'switches_per_sbs_per_s', 'Switches per SBS (1/s)', 'Milan: switching', '22_milan_episode_switching.png', G, days),
    ]
    print('written csv/milan_episode_metrics.csv and', ', '.join(made))

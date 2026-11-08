#!/usr/bin/env python3
"""CSV tables and graphs for a results folder produced by run-final-experiment.py. Uses logged data only.

Expected layout (ROOT):
  training/<method>-seed<s>/            trainer output (episodes.csv, steps.csv, ...)
  evaluation/<method>-seed<s>-l<load>/  greedy evaluation (evaluate-ddqn.py)
  evaluation/always-active-l<load>/     all-ACTIVE baseline (run-all-active-baseline.py)
  evaluation/<method>-seed<s>-lmilan-<day>/, always-active-lmilan-<day>/   real Milan trace (one episode per 10-min slot)
  grid/ranking.json                     optional grid-search ranking
Writes ROOT/csv/*.csv and ROOT/graphs/*.png.

Usage: python3 plot-results.py ROOT
"""
import csv, json, math, re, sys, statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(sys.argv[1]).resolve()
CSV, GRAPHS = ROOT / 'csv', ROOT / 'graphs'
CSV.mkdir(exist_ok=True); GRAPHS.mkdir(exist_ok=True)
BITS_PER_PACKET = 1200 * 8
STEP_S = 1e-3
try:  # number of SBSs of this run's network set-up (envs.py), recorded in experiment.json; 7 for runs up to v9
    _common = json.loads((ROOT / 'experiment.json').read_text()).get('common', [])
    N_SBS = int(_common[_common.index('--sbs') + 1]) if '--sbs' in _common else 7
except (OSError, ValueError):
    N_SBS = 7
# Short legend names (user graph rule, 4 Nov 2026): no long descriptions in legends.
# 'fed-ppo-sampled' = the same PPO models tested with sampled actions (run-ppo-sampled.py, 8 Nov 2026).
LABEL = {'fed-ddqn': 'Federated DDQN', 'fed-ppo': 'Federated PPO', 'fed-ppo-sampled': 'Federated PPO (sampled)',
         'fed-qlearning': 'Federated Q-learning',
         'ind-ddqn': 'Independent DDQN', 'ind-ppo': 'Independent PPO', 'ind-qlearning': 'Independent Q-learning',
         'federated': 'Federated DDQN (FedAvg)', 'independent': 'Independent DDQN', 'always-active': 'Always ACTIVE'}
COLOR = {'fed-ddqn': '#1f77b4', 'fed-ppo': '#2ca02c', 'fed-ppo-sampled': '#17becf', 'fed-qlearning': '#9467bd', 'ind-ddqn': '#ff7f0e',
         'ind-ppo': '#98df8a', 'ind-qlearning': '#c5b0d5', 'federated': '#1f77b4', 'independent': '#ff7f0e', 'always-active': '#555555'}
ORDER = list(LABEL)
MODES = ['ACTIVE', 'SM1', 'SM2', 'SM3']
# SINR quality levels (supervisor, 2026-10-25): > 15 dB Excellent, 10-15 Good, 5-10 Fair / Regular, < 5 Poor (not a CP2 value).
SINR_BANDS = [(15, 'Excellent (> 15 dB)', '#2ca02c'), (10, 'Good (10-15 dB)', '#bcbd22'), (5, 'Fair (5-10 dB); Poor below', '#d62728')]
QOS_LINE = (5, 'QoS limit 5%')


def read_csv(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    if not rows:
        return
    with open(CSV / name, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def last_mbs_energy(log):
    """MBS modeled energy (J) from the last complete '@FYP' line of one simulator log.

    Reads the log backwards and skips a line cut off mid-write (a stopped run can leave one).
    Returns 0.0 when the log has no complete observation.
    """
    for line in reversed(log.read_text(errors='replace').splitlines()):
        if line.startswith('@FYP '):
            try:
                return json.loads(line[5:]).get('mbs', {}).get('modeled_energy_j', 0.0)
            except json.JSONDecodeError:
                continue
    return 0.0


def mbs_energy(run):
    """MBS modeled energy summed over the episodes (one simulator log each) of a run."""
    return sum(last_mbs_energy(log) for log in run.glob('simulator-*.log'))


def eval_metrics(run):
    eps = read_csv(run / 'episodes.csv')
    steps = read_csv(run / 'steps.csv')
    n_ep = len({r['episode'] for r in eps})
    seconds = sum(float(r['steps']) for r in eps) / N_SBS * STEP_S  # simulated time per episode set
    e_sbs = sum(float(r['modeled_energy_j']) for r in eps)
    e_mbs = mbs_energy(run)
    deliv = sum(float(r['delivered_packets']) for r in eps)
    drops = sum(float(r['dropped_packets']) for r in eps)
    bits = deliv * BITS_PER_PACKET
    mode_steps = [0] * 4
    tj = run / 'transitions.jsonl'
    if tj.exists():
        for line in tj.open():
            s = json.loads(line)['next_state']
            mode_steps[s[3:7].index(1.0)] += 1
    sinr = [float(r['sinr_db']) for r in steps if r.get('sinr_db') not in ('', None, 'None')]
    return dict(
        episodes=n_ep,
        sbs_power_w=e_sbs / (N_SBS * seconds),
        mbs_power_w=e_mbs / seconds,
        network_power_w=(e_sbs + e_mbs) / seconds,
        throughput_mbps_per_sbs=bits / (N_SBS * seconds) / 1e6,
        ee_sbs_bit_per_j=bits / e_sbs if e_sbs else float('nan'),
        ee_network_bit_per_j=bits / (e_sbs + e_mbs) if e_sbs + e_mbs else float('nan'),
        drop_rate=drops / max(1, drops + deliv),
        delay_ms=sum(float(r['mean_delivered_delay_ms']) * float(r['delivered_packets']) for r in eps) / max(1, deliv),
        reward_per_step=st.mean(float(r['reward']) for r in steps),
        switches_per_sbs_per_s=sum(float(r.get('switch_initiated') or 0) for r in steps) / (N_SBS * seconds),
        sinr_mean_db=st.mean(sinr) if sinr else float('nan'),
        **{f'time_{m.lower()}': mode_steps[i] / max(1, sum(mode_steps)) for i, m in enumerate(MODES)},
    )


# ---------------- evaluation ----------------
runs = defaultdict(dict)  # (method, seed) -> load -> metrics
milan_runs = defaultdict(dict)  # (method, seed) -> day -> metrics
pat = re.compile(r'^(?P<method>.+?)(?:-seed(?P<seed>\d+))?-l(?P<load>[\d.]+|milan-[\d-]+)$')
for d in sorted((ROOT / 'evaluation').iterdir()):
    m = pat.match(d.name)
    if d.is_dir() and m and (d / 'episodes.csv').exists():
        target = milan_runs if m['load'].startswith('milan-') else runs
        target[(m['method'], m['seed'] or '-')][m['load'].removeprefix('milan-')] = eval_metrics(d)
loads = sorted({l for v in runs.values() for l in v}, key=float)
methods = [m for m in ORDER if any(k[0] == m for k in list(runs) + list(milan_runs))]
base = {l: runs[('always-active', '-')][l] for l in loads if l in runs.get(('always-active', '-'), {})}

rows = []
for (method, seed), by_load in sorted(runs.items()):
    for l, m in sorted(by_load.items(), key=lambda x: float(x[0])):
        b = base.get(l)
        rows.append(dict(method=method, seed=seed, load=l, **{k: round(v, 6) for k, v in m.items()},
                         sbs_energy_saving_pct=round(100 * (1 - m['sbs_power_w'] / b['sbs_power_w']), 3) if b else '',
                         network_energy_saving_pct=round(100 * (1 - m['network_power_w'] / b['network_power_w']), 3) if b else ''))
write_csv('evaluation_by_seed.csv', rows)

summary = {}  # (method, load) -> metric -> (mean, std)
for method in methods:
    for l in loads:
        rs = [r for r in rows if r['method'] == method and r['load'] == l]
        if rs:
            summary[(method, l)] = {k: (float(np.mean([float(r[k]) for r in rs])), float(np.std([float(r[k]) for r in rs])))
                                    for k in rs[0] if k not in ('method', 'seed', 'load') and rs[0][k] != ''}
write_csv('evaluation_summary.csv', [dict(method=m, load=l, seeds=sum(1 for r in rows if r['method'] == m and r['load'] == l),
                                          **{f'{k}_mean': round(v[0], 6) for k, v in s.items()},
                                          **{f'{k}_std': round(v[1], 6) for k, v in s.items()})
                                     for (m, l), s in summary.items()])


def metric_plot(fname, key, ylabel, title, scale=1.0, hline=None, methods_=None, logy=False, bands=False):
    """One metric against the fixed evaluation loads: mean over training seeds (dot) with ± std.

    Short title and legend names; the unit is in brackets in ylabel.
    bands=True adds the SINR quality levels (SINR graph only).
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = [float(l) for l in loads]
    for method in methods_ or methods:
        pts = [(float(l), summary[(method, l)][key]) for l in loads if (method, l) in summary and key in summary[(method, l)]]
        if not pts:
            continue
        xs, ms = zip(*pts)
        mean = np.array([m[0] for m in ms]) * scale; std = np.array([m[1] for m in ms]) * scale
        ax.errorbar(xs, mean, yerr=std, marker='o', capsize=3, label=LABEL[method], color=COLOR[method])
    if hline:
        ax.axhline(hline[0], ls=':', color='red', lw=1.3, label=hline[1])
    if bands:
        for y, label, c in SINR_BANDS:
            ax.axhline(y, color=c, ls='--', lw=1.3, label=label)
    ax.set_xlabel('Traffic load factor'); ax.set_ylabel(ylabel); ax.set_title(title); ax.set_xticks(x)
    if logy:
        ax.set_yscale('log')
    ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(GRAPHS / fname, dpi=150); plt.close(fig)


# ---- graphs against the fixed loads ----
# SBS EE is the main EE graph (user decision 8 Nov 2026, option A): CP2 defines SBS power only and gives NO MBS power;
# the simulator's MBS power reuses the SBS model as a placeholder, so network power/EE are extras marked "assumed MBS power".
# SINR is shown against load here (fixed-load runs); the per-episode SINR graph is in plot-episode-metrics.py.
if summary:
    metric_plot('01_sinr_vs_load.png', 'sinr_mean_db', 'SINR (dB)', 'SINR', bands=True)
    metric_plot('02_power_consumption_vs_load.png', 'sbs_power_w', 'Power per SBS (W)', 'SBS power')
    metric_plot('02b_network_power_vs_load.png', 'network_power_w', 'Network power (W)', 'Network power (assumed MBS power)')
    metric_plot('04_energy_efficiency_vs_load.png', 'ee_sbs_bit_per_j', 'SBS EE (Mbit/J)', 'SBS energy efficiency', scale=1e-6)
    metric_plot('04b_energy_efficiency_network_vs_load.png', 'ee_network_bit_per_j', 'Network EE (Mbit/J)',
                'Network EE (assumed MBS power)', scale=1e-6)
    metric_plot('05_energy_saving_vs_load.png', 'sbs_energy_saving_pct', 'Energy saving (%)',
                'Energy saving vs Always ACTIVE', methods_=[m for m in methods if m != 'always-active'])
    metric_plot('06_throughput_vs_load.png', 'throughput_mbps_per_sbs', 'Throughput per SBS (Mbps)', 'Throughput')
    metric_plot('07_delay_vs_load.png', 'delay_ms', 'Delay (ms)', 'Packet delay')
    metric_plot('08_packet_drop_vs_load.png', 'drop_rate', 'Packet drop (%)', 'Packet drop', scale=100, hline=QOS_LINE)
    metric_plot('10_switching_vs_load.png', 'switches_per_sbs_per_s', 'Switches per SBS (1/s)', 'Mode switching')
    metric_plot('11_reward_vs_load.png', 'reward_per_step', 'Reward per step', 'Reward')

    # Sleep-mode utilisation (time in each physical mode), one panel per DDQN method.
    learners = [m for m in methods if m != 'always-active']
    cols = min(2, len(learners)); nrows = math.ceil(len(learners) / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(6.5 * cols, 4.5 * nrows), squeeze=False)
    for ax in axes.flat[len(learners):]:
        ax.axis('off')
    for ax, method in zip(axes.flat, learners):
        bottom = np.zeros(len(loads))
        for i, mode in enumerate(MODES):
            vals = np.array([100 * summary[(method, l)][f'time_{mode.lower()}'][0] if (method, l) in summary else 0 for l in loads])
            ax.bar(loads, vals, bottom=bottom, label=mode); bottom += vals
        ax.set_xlabel('Traffic load factor'); ax.set_ylabel('Time in mode (%)'); ax.set_title(f'Sleep modes: {LABEL[method]}')
        ax.legend(loc='lower right')
    fig.tight_layout(); fig.savefig(GRAPHS / '09_sleep_mode_utilisation.png', dpi=150); plt.close(fig)

# ---------------- SINR ----------------
sinr_rows = []
for (method, seed), by_load in sorted(runs.items()):
    for l in by_load:
        d = ROOT / 'evaluation' / (f'{method}-seed{seed}-l{l}' if seed != '-' else f'{method}-l{l}')
        for r in read_csv(d / 'steps.csv'):
            if r.get('sinr_db') not in ('', None, 'None'):
                sinr_rows.append((method, seed, l, int(r['episode']), int(r['step']), int(r['agent']), float(r['sinr_db'])))
# Samples are the logged per-step SINR (only while an SBS serves); an SBS asleep the whole episode has none.
# The old time-in-episode SINR graph is removed (user graph rule); SINR vs load is graph 01 above.
# Kept: SINR percentiles per load (CSV) and the distribution over all loads (01b).
if sinr_rows:
    write_csv('sinr_summary.csv', [dict(method=m, load=l, samples=len(v), mean_db=round(st.mean(v), 3), p5_db=round(np.percentile(v, 5), 3),
                                        p50_db=round(np.percentile(v, 50), 3), p95_db=round(np.percentile(v, 95), 3))
                                   for m in methods for l in loads
                                   for v in [[x[6] for x in sinr_rows if x[0] == m and x[2] == l]] if v])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method in methods:
        v = np.sort([x[6] for x in sinr_rows if x[0] == method])
        if len(v):
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=COLOR[method], label=LABEL[method])
    for y, label, c in SINR_BANDS:
        ax.axvline(y, color=c, ls='--', lw=1.3, label=label)
    ax.set_xlabel('SINR (dB)'); ax.set_ylabel('CDF'); ax.set_title('SINR distribution (all loads)')
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(GRAPHS / '01b_sinr_cdf.png', dpi=150); plt.close(fig)

# ---------------- training / convergence ----------------
# v9 look (user chose it again, 8 Nov 2026): 25-episode trailing moving average per seed, bold = mean of the seeds,
# band = range of the seeds. The fuller training graphs (reward terms, EE, SINR per episode, chosen checkpoint)
# are made by plot-episode-metrics.py in the same style.
def moving(xs, w):
    """v9 moving average: mean of this value and the w-1 before it."""
    return [st.mean(xs[max(0, i - w + 1):i + 1]) for i in range(len(xs))]


train_rows, curves = [], defaultdict(dict)
for d in sorted((ROOT / 'training').glob('*-seed*')):
    if not (d / 'episodes.csv').exists():
        continue
    method, seed = d.name.rsplit('-seed', 1)
    by = defaultdict(list)
    for r in read_csv(d / 'episodes.csv'):
        by[int(r['episode'])].append(r)
    eps = sorted(by)
    reward = [st.mean(float(r['mean_reward']) for r in by[e]) for e in eps]
    loss = [st.mean(float(r['mean_ddqn_loss']) for r in by[e] if r['mean_ddqn_loss'])
            if any(r['mean_ddqn_loss'] for r in by[e]) else float('nan') for e in eps]
    curves[method][seed] = (eps, reward, [float(by[e][0]['epsilon_end']) for e in eps], loss)
    for e, rw in zip(eps, reward):
        r0 = by[e]
        dl = sum(float(r['delivered_packets']) for r in r0); dr = sum(float(r['dropped_packets']) for r in r0)
        train_rows.append(dict(method=method, seed=seed, episode=e, load=round(float(r0[0]['load']), 4), reward=round(rw, 6),
                               epsilon=r0[0]['epsilon_end'], ddqn_loss=r0[0]['mean_ddqn_loss'],
                               drop_rate=round(dr / max(1, dl + dr), 6),
                               awake_share=round(sum(float(r['action_active']) for r in r0) / (len(r0) * float(r0[0]['steps'])), 6)))
write_csv('training_curves.csv', train_rows)

conv = []
if curves:
    fig, ax = plt.subplots(figsize=(9, 5))
    for method, seeds in curves.items():
        n = min(len(v[0]) for v in seeds.values())
        raw = np.array([v[1][:n] for v in seeds.values()])
        x = seeds[next(iter(seeds))][0][:n]
        # v9 look (user chose it, 8 Nov 2026): 25-episode moving average of each seed (trailing, as v9);
        # bold = mean of those curves, band = lowest to highest seed. No faint raw dots.
        sm = np.array([moving(list(r), 25) for r in raw])
        if len(raw) > 1:
            ax.fill_between(x, sm.min(0), sm.max(0), color=COLOR.get(method), alpha=.2, lw=0)
        ax.plot(x, sm.mean(0), lw=1.8, color=COLOR.get(method), label=LABEL.get(method, method))
        if n < 200:
            continue
        last, prev = raw[:, -100:].mean(), raw[:, -200:-100].mean()
        conv.append(dict(method=method, seeds=len(seeds), episodes=n, mean_reward_last100=round(last, 4),
                         mean_reward_prev100=round(prev, 4), change=round(last - prev, 4),
                         std_last100_across_episodes=round(raw[:, -100:].mean(0).std(), 4)))
    warm = json.loads(next((ROOT / 'training').glob('*-seed*/config.json')).read_text()).get('warmup_active_episodes', 0)
    if warm:
        ax.axvspan(0, warm, color='grey', alpha=.12, label='Warm-up')
    ax.set_xlabel('Episode'); ax.set_ylabel('Reward per step'); ax.set_title('Training reward')
    ax.grid(alpha=.3); ax.legend(fontsize=8, markerscale=2)
    fig.tight_layout(); fig.savefig(GRAPHS / '03_reward_convergence.png', dpi=150); plt.close(fig)
    write_csv('convergence.csv', conv)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for method, seeds in curves.items():
        v = next(iter(seeds.values()))
        a1.plot(v[0], v[2], color=COLOR.get(method), label=LABEL.get(method, method))
        n = min(len(s[0]) for s in seeds.values())
        loss = np.nanmean(np.array([s[3][:n] for s in seeds.values()]), 0)
        if not np.isnan(loss).all():  # PPO/Q-learning have no DDQN loss
            # v9 look: 25-episode moving average; bold = mean of the seeds, band = range of the seeds' own averaged curves
            ok = ~np.isnan(loss)
            xs = np.asarray(v[0][:n])[ok]
            per_seed = np.array([np.asarray(s[3][:n], float)[ok] for s in seeds.values()])
            if len(per_seed) > 1 and not np.isnan(per_seed).any():
                sm = np.array([moving(list(r), 25) for r in per_seed])
                a2.fill_between(xs, sm.min(0), sm.max(0), color=COLOR.get(method), alpha=.2, lw=0)
            a2.plot(xs, moving(list(loss[ok]), 25), lw=1.8,
                    color=COLOR.get(method), label=LABEL.get(method, method))
    a1.set_xlabel('Episode'); a1.set_ylabel('Epsilon'); a1.set_title('Exploration (PPO: no epsilon)'); a1.grid(alpha=.3); a1.legend()
    a2.set_xlabel('Episode'); a2.set_ylabel('Training loss'); a2.set_title('Training loss'); a2.set_yscale('symlog', linthresh=1e-3)
    a2.grid(alpha=.3); a2.legend(markerscale=2)
    fig.tight_layout(); fig.savefig(GRAPHS / '12_epsilon_and_loss.png', dpi=150); plt.close(fig)


# ---------------- real Milan traffic trace ----------------
def milan_slots(run):
    """Per 10-min slot (one episode): load, SBS/MBS power, drop rate, reward."""
    by = defaultdict(list)
    for r in read_csv(run / 'episodes.csv'):
        by[int(r['episode'])].append(r)
    out = []
    for ep in sorted(by):
        rs = by[ep]
        secs = float(rs[0]['steps']) * STEP_S
        log = run / f'simulator-{ep}.log'
        mbs = last_mbs_energy(log) if log.exists() else 0.0
        e = sum(float(r['modeled_energy_j']) for r in rs)
        dl = sum(float(r['delivered_packets']) for r in rs); dr = sum(float(r['dropped_packets']) for r in rs)
        out.append(dict(slot=int(rs[0]['slot']), time=rs[0]['time'], mean_load=round(float(rs[0]['load']), 4),
                        sbs_power_w=round(e / (N_SBS * secs), 4), network_power_w=round((e + mbs) / secs, 4),
                        drop_rate=round(dr / max(1, dl + dr), 6), throughput_mbps_per_sbs=round(dl * BITS_PER_PACKET / (N_SBS * secs) / 1e6, 4),
                        reward=round(st.mean(float(r['mean_reward']) for r in rs), 6)))
    return out


if milan_runs:
    days = sorted({d for v in milan_runs.values() for d in v})
    mbase = {d: milan_runs[('always-active', '-')][d] for d in days if d in milan_runs.get(('always-active', '-'), {})}
    mrows, slot_rows = [], []
    for (method, seed), by_day in sorted(milan_runs.items()):
        for day, m in sorted(by_day.items()):
            b = mbase.get(day)
            run = ROOT / 'evaluation' / (f'{method}-seed{seed}-lmilan-{day}' if seed != '-' else f'{method}-lmilan-{day}')
            slots = milan_slots(run)
            slot_rows += [dict(method=method, seed=seed, day=day, **r) for r in slots]
            mrows.append(dict(method=method, seed=seed, day=day, **{k: round(v, 6) for k, v in m.items()},
                              sbs_energy_saving_pct=round(100 * (1 - m['sbs_power_w'] / b['sbs_power_w']), 3) if b else '',
                              network_energy_saving_pct=round(100 * (1 - m['network_power_w'] / b['network_power_w']), 3) if b else '',
                              slots_over_5pct_drop=round(sum(r['drop_rate'] > .05 for r in slots) / max(1, len(slots)), 4)))
    write_csv('milan_by_seed.csv', mrows)
    write_csv('milan_by_slot.csv', slot_rows)
    msum = {}
    for method in methods:
        for day in days:
            rs = [r for r in mrows if r['method'] == method and r['day'] == day]
            if rs:
                msum[(method, day)] = {k: (float(np.mean([float(r[k]) for r in rs])), float(np.std([float(r[k]) for r in rs])))
                                       for k in rs[0] if k not in ('method', 'seed', 'day') and rs[0][k] != ''}
    write_csv('milan_summary.csv', [dict(method=m, day=d, seeds=sum(1 for r in mrows if r['method'] == m and r['day'] == d),
                                         **{f'{k}_mean': round(v[0], 6) for k, v in s.items()},
                                         **{f'{k}_std': round(v[1], 6) for k, v in s.items()})
                                    for (m, d), s in msum.items()])

    def profile(fname, key, ylabel, title, scale=1.0, hline=None):
        fig, axes = plt.subplots(len(days), 1, figsize=(11, 4.2 * len(days)), squeeze=False)
        for ax, day in zip(axes[:, 0], days):
            load_line = None
            for method in methods:
                per_seed = defaultdict(dict)
                for r in slot_rows:
                    if r['method'] == method and r['day'] == day:
                        per_seed[r['seed']][r['time']] = r  # by clock time: slot numbers depend on which trace file was used
                if not per_seed:
                    continue
                first = per_seed[next(iter(per_seed))]
                slots_ = sorted(first)
                y = np.array([[per_seed[s][k][key] for k in slots_] for s in per_seed]) * scale
                hours = np.array([int(first[k]['time'][11:13]) + int(first[k]['time'][14:16]) / 60 for k in slots_])
                # One real dot per 10-min slot (mean over seeds); a thin line only links the dots, no smoothing.
                style = dict(lw=.6, ms=5, alpha=.5) if method == 'always-active' else dict(lw=.6, ms=3)
                ax.plot(hours, y.mean(0), marker='o', color=COLOR[method], label=LABEL[method], **style)
                if method != 'always-active' and len(per_seed) > 1:
                    ax.fill_between(hours, y.min(0), y.max(0), color=COLOR[method], alpha=.12)
                load_line = (hours, [first[k]['mean_load'] for k in slots_])
            if hline:
                ax.axhline(hline[0], ls=':', color='red', lw=1.3, label=hline[1])
            if load_line:
                ax2 = ax.twinx()
                ax2.fill_between(load_line[0], load_line[1], color='grey', alpha=.12, step='mid')
                ax2.set_ylabel('Milan load factor (grey)'); ax2.set_ylim(0, max(load_line[1]) * 2.5)
                ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)  # lines above the traffic shading
            ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3)); ax.set_xlabel('Hour of day (h)')
            ax.set_ylabel(ylabel); ax.set_title(f'{title} ({day})'); ax.grid(alpha=.3); ax.legend(fontsize=8, loc='upper left')
        fig.tight_layout(); fig.savefig(GRAPHS / fname, dpi=150); plt.close(fig)

    # ---- Milan graphs: over the day per slot (14-15b) and the whole-day summary bars (16) ----
    # Network power uses SBS + MBS energy, so sleeping that pushes traffic to the MBS is not hidden.
    # Short titles; units in brackets.
    profile('14_milan_power_profile.png', 'sbs_power_w', 'Power per SBS (W)', 'Milan: SBS power')
    profile('14b_milan_network_power_profile.png', 'network_power_w', 'Network power (W)', 'Milan: network power (assumed MBS power)')
    profile('15_milan_drop_profile.png', 'drop_rate', 'Packet drop (%)', 'Milan: packet drop', scale=100, hline=QOS_LINE)
    profile('15b_milan_reward_profile.png', 'reward', 'Reward per step', 'Milan: reward')

    learners = [m for m in methods if m != 'always-active' and any((m, d) in msum for d in days)]
    panels = [('sbs_energy_saving_pct', 'Energy saving (%)', 1), ('drop_rate', 'Packet drop (%)', 100),
              ('ee_sbs_bit_per_j', 'SBS EE (Mbit/J)', 1e-6), ('reward_per_step', 'Reward per step', 1)]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.8))
    width = .8 / max(1, len(days))
    for ax, (key, ylabel, scale) in zip(axes, panels):
        shown = learners + (['always-active'] if key != 'sbs_energy_saving_pct' else [])
        for j, day in enumerate(days):
            vals = [msum.get((m, day), {}).get(key, (np.nan, 0)) for m in shown]
            ax.bar(np.arange(len(shown)) + j * width, [v[0] * scale for v in vals], width, yerr=[v[1] * scale for v in vals],
                   capsize=3, label=day, color=[COLOR[m] for m in shown], alpha=1 - .6 * j / max(1, len(days) - 1), edgecolor='black', lw=.5)
        if key == 'drop_rate':
            ax.axhline(QOS_LINE[0], ls=':', color='red', lw=1.3)
        ax.set_xticks(np.arange(len(shown)) + width * (len(days) - 1) / 2)
        ax.set_xticklabels([LABEL[m] for m in shown], rotation=30, ha='right', fontsize=7)
        ax.set_ylabel(ylabel); ax.grid(alpha=.3, axis='y')
    axes[0].legend(title='Day (solid = first)', fontsize=7)
    fig.suptitle('Milan week (mean ± std over seeds)')
    fig.tight_layout(); fig.savefig(GRAPHS / '16_milan_summary.png', dpi=150); plt.close(fig)

# ---------------- grid search ----------------
gp = ROOT / 'grid' / 'ranking.json'
if gp.exists() and (ROOT / 'grid' / 'grid_search.png').exists():  # multi-agent grid (grid-search.py) made its own graph
    import shutil
    shutil.copy2(ROOT / 'grid' / 'grid_search.png', GRAPHS / '13_grid_search.png')
    shutil.copy2(ROOT / 'grid' / 'ranking.csv', CSV / 'grid_ranking.csv')
elif gp.exists():
    g = json.loads(gp.read_text())
    write_csv('grid_ranking.csv', [dict(rank=i + 1, **r) for i, r in enumerate(g)])
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, r in enumerate(g):
        ax.scatter(100 * r['drop'], r['power_w'], color='#2ca02c' if r['feasible'] else '#d62728', s=60 if i == 0 else 25,
                   marker='*' if i == 0 else 'o')
        if i == 0:
            ax.annotate('selected: ' + r['name'], (100 * r['drop'], r['power_w']), fontsize=8, xytext=(5, 5), textcoords='offset points')
    ax.axvline(QOS_LINE[0], ls=':', color='red', label=QOS_LINE[1])
    ax.set_xlabel('Packet drop (%)'); ax.set_ylabel('SBS power (W)')
    ax.set_title('DDQN grid search'); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(GRAPHS / '13_grid_search.png', dpi=150); plt.close(fig)

print('csv:', sorted(p.name for p in CSV.glob('*.csv')))
print('graphs:', sorted(p.name for p in GRAPHS.glob('*.png')))
for c in conv:
    print('convergence', c)

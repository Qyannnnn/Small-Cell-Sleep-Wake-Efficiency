"""Training graphs against episode (supervisor request): each CP2 reward term, the total reward, packet drop, energy
efficiency, SINR and energy use, for every agent of a final run, with the always-ACTIVE baseline on the same episodes
(run-training-baseline.py) where available.

Per episode the values are network level: mean over the SBSs and 128 steps (reward terms, SINR while serving) or
totals over them (drop = dropped / (delivered + dropped); energy efficiency = delivered bits / SBS energy).
Lines = mean over the training seeds of a 25-episode moving average; band = range over the seeds.
Note: the training load is drawn from U(0.3, 2.0) every episode, so episode values move with the load; the baseline
line runs the same loads and traffic, which makes the agent-vs-baseline gap the meaningful part.

Usage: python3 plot-episode-metrics.py --final-dir results/final-v9-wl3_<time> [--baseline-dir results/training-baseline_<time>]
Writes <final-dir>/csv/training_episode_metrics.csv and <final-dir>/graphs/20_episode_*.png"""
import argparse, csv, io, json, subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

W = {'E': 1, 'R': 1, 'L': 3, 'D': 1, 'C': 0.2}  # CP2 weights (training reward of the w_L 3 runs)
LABEL = {'fed-ddqn': 'DF-DRL-ASM (federated DDQN)', 'fed-ppo': 'Federated PPO', 'fed-qlearning': 'Federated Q-learning',
         'ind-ddqn': 'Independent DDQN', 'always-active': 'Always ACTIVE (same episodes)'}
COLOR = {'fed-ddqn': '#1f77b4', 'fed-ppo': '#2ca02c', 'fed-qlearning': '#9467bd', 'ind-ddqn': '#ff7f0e', 'always-active': '#555555'}
PACKET_BITS = 1200 * 8
STEP_S = 0.001
MA = 25
# SINR quality levels (supervisor): > 15 dB Excellent, 10-15 dB Good, 5-10 dB Fair / Regular, < 5 dB Poor
SINR_LEVELS = [(15, 'Excellent > 15 dB'), (10, 'Good 10-15 dB'), (5, 'Fair 5-10 dB; Poor < 5 dB')]
SINR_TEXT = 'Excellent > 15 dB, Good 10-15 dB, Fair 5-10 dB, Poor < 5 dB'


def read_steps(run_dir):
    p = run_dir / 'steps.csv'
    if p.exists():
        return p.read_text()
    return subprocess.run(['tar', '-xJOf', str(run_dir / 'raw-logs.tar.xz'), 'steps.csv'], capture_output=True, check=True, text=True).stdout


def per_episode(job):
    """One training (or baseline) run -> one row per episode."""
    method, seed, run_dir, weights_wl = job
    loads = {}
    if (run_dir / 'episodes.csv').exists():
        for r in csv.DictReader(open(run_dir / 'episodes.csv')):
            loads.setdefault(int(r['episode']), float(r['load']))
    acc = defaultdict(lambda: defaultdict(float))
    for r in csv.DictReader(io.StringIO(read_steps(run_dir))):
        a = acc[int(r['episode'])]
        a['n'] += 1
        for k, c in [('E', 'energy'), ('R', 'throughput'), ('L', 'loss_component'), ('D', 'delay'), ('C', 'switching'), ('reward', 'reward')]:
            a[k] += float(r[c])
        a['power'] += float(r['power_w'])
        a['delivered'] += float(r['delivered_packets']); a['drops'] += float(r['drops']); a['arrivals'] += float(r['arrivals'])
        a['delay_sum'] += float(r['delivered_delay_sum_s'])
        if r['sinr_db'] not in ('', None) and float(r['sinr_samples'] or 0) > 0:
            a['sinr'] += float(r['sinr_db']); a['sinr_n'] += 1
        a['switches'] += float(r['switch_initiated'] or 0)
    rows = []
    for e in sorted(acc):
        a = acc[e]; n = a['n']
        energy_j = a['power'] * STEP_S
        cp2 = a['E'] / n + a['R'] / n - 3 * a['L'] / n - a['D'] / n - 0.2 * a['C'] / n
        rows.append(dict(method=method, seed=seed, episode=e, load=loads.get(e, ''),
                         E=a['E'] / n, R=a['R'] / n, L=a['L'] / n, D=a['D'] / n, C=a['C'] / n,
                         reward_logged=a['reward'] / n, reward_cp2=cp2,
                         sbs_power_w=a['power'] / n, drop_pct=100 * a['drops'] / max(1, a['delivered'] + a['drops']),
                         ee_mbit_per_j=a['delivered'] * PACKET_BITS / energy_j / 1e6 if energy_j else 0,
                         sinr_db=a['sinr'] / a['sinr_n'] if a['sinr_n'] else float('nan'),
                         throughput_mbps_per_sbs=a['delivered'] * PACKET_BITS / (n * STEP_S) / 1e6,  # n = SBS-steps
                         delay_ms=1000 * a['delay_sum'] / max(1, a['delivered']),
                         switches_per_sbs_per_s=a['switches'] / (n * STEP_S)))
    return rows


def moving(y):
    y = np.asarray(y, float)
    return np.array([np.nanmean(y[max(0, i - MA + 1):i + 1]) for i in range(len(y))])


def figure(data, key, ylabel, title, fname, out, pct_of_baseline=False, hlines=()):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    base = data.get('always-active', {})
    for m in [m for m in LABEL if m in data and not (pct_of_baseline and m == 'always-active')]:  # baseline = the 100% line
        curves, raws = [], []
        for s, rows in sorted(data[m].items()):
            y = np.array([r[key] for r in rows], float)
            if pct_of_baseline:
                if s not in base:
                    continue
                y = 100 * y / np.array([r[key] for r in base[s]], float)
            raws.append(y); curves.append(moving(y))
        if not curves:
            continue
        n = min(map(len, curves)); C = np.array([c[:n] for c in curves]); x = np.arange(n)
        raw = np.nanmean(np.array([r[:n] for r in raws]), axis=0)  # each episode, mean over the seeds
        ls = '--' if m == 'always-active' else '-'
        ax.plot(x, raw, color=COLOR[m], lw=.6, alpha=.22)
        ax.plot(x, C.mean(0), color=COLOR[m], lw=2.2, ls=ls, label=f'{LABEL[m]} ({len(curves)} seeds)')
        if m != 'always-active':
            ax.fill_between(x, C.min(0), C.max(0), color=COLOR[m], alpha=.1, lw=0)
    if pct_of_baseline:
        ax.axhline(100, color='#555555', ls='--', lw=1.5, label='Always ACTIVE = 100%')
    for yv, lab in hlines:
        ax.axhline(yv, color='red', ls=':', lw=1.2); ax.text(1.0, yv, f' {lab}', color='red', va='center', fontsize=8, transform=ax.get_yaxis_transform())
    ax.axvspan(0, 20, color='#bbbbbb', alpha=.35, lw=0, label='ACTIVE warm-up, DDQN and Q-learning only (20 episodes)')
    ax.set_xlabel('Training episode'); ax.set_ylabel(ylabel); ax.grid(alpha=.3)
    ax.set_title(f'{title}\n(faint = each episode, mean of seeds; bold = {MA}-episode moving average; band = range over seeds; '
                 f'load ~ U(0.3, 2.0) per episode)', fontsize=9.5)
    ax.legend(fontsize=8, loc='best')
    fig.tight_layout(); fig.savefig(out / fname, dpi=150); plt.close(fig)
    return fname


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--final-dir', type=Path, required=True)
    ap.add_argument('--baseline-dir', type=Path)
    args = ap.parse_args()
    FIN = args.final_dir.resolve()
    jobs = [(p.name.rsplit('-seed', 1)[0], p.name.rsplit('-seed', 1)[1], p, None)
            for p in sorted((FIN / 'training').glob('*-seed*')) if p.is_dir()]
    if args.baseline_dir:
        jobs += [('always-active', p.name.rsplit('-seed', 1)[1], p, None)
                 for p in sorted(args.baseline_dir.resolve().glob('always-active-seed*')) if p.is_dir() and (p / 'summary.json').exists()]
    with ProcessPoolExecutor(min(len(jobs), 20)) as ex:
        allrows = [r for rows in ex.map(per_episode, jobs) for r in rows]
    with open(FIN / 'csv' / 'training_episode_metrics.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0])); w.writeheader(); w.writerows(allrows)
    data = defaultdict(lambda: defaultdict(list))
    for r in allrows:
        data[r['method']][r['seed']].append(r)
    G = FIN / 'graphs'
    made = []
    cfg0 = json.loads(next(p for p in sorted((FIN / 'training').glob('*-seed*/config.json'))).read_text())
    rref = cfg0.get('throughput_reference_mbps', 75)
    for k, name, desc in [('E', 'energy', 'E = (22.7 W - P) / 22.7 W, weight +1'), ('R', 'throughput', f'R = min(1, Mbps / {rref:g}), weight +1'),
                          ('L', 'packet_loss', 'L = dropped / (served + dropped), weight -3'), ('D', 'delay', 'D = min(1, delay / 50 ms), weight -1'),
                          ('C', 'switching', 'C = 1 when a mode change starts, weight -0.2')]:
        made.append(figure(data, k, f'Reward term {k} (mean per SBS per step)', f'Reward term {k} during training: {desc}',
                           f'20_episode_term_{k}_{name}.png', G))
    made.append(figure(data, 'reward_cp2', 'Reward per SBS per step (CP2 weights)', 'Total reward during training', '20_episode_reward.png', G))
    made.append(figure(data, 'drop_pct', 'Packet drop (%)', 'Packet drop during training', '20_episode_packet_drop.png', G,
                       hlines=[(5, 'CP2 QoS limit 5%')]))
    made.append(figure(data, 'ee_mbit_per_j', 'SBS energy efficiency (Mbit/J)', 'Energy efficiency during training', '20_episode_energy_efficiency.png', G))
    made.append(figure(data, 'ee_mbit_per_j', 'Energy efficiency (% of always ACTIVE, same episode)', 'Energy efficiency during training, relative to always ACTIVE',
                       '20_episode_energy_efficiency_pct.png', G, pct_of_baseline=True))
    made.append(figure(data, 'sbs_power_w', 'Energy use (% of always ACTIVE, same episode)', 'SBS energy use during training, relative to always ACTIVE',
                       '20_episode_energy_use_pct.png', G, pct_of_baseline=True))
    made.append(figure(data, 'sinr_db', 'SINR while serving (dB)', f'SINR during training (quality levels: {SINR_TEXT})',
                       '20_episode_sinr.png', G, hlines=SINR_LEVELS))
    print('written csv/training_episode_metrics.csv and', ', '.join(made))

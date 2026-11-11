"""Training graphs against episode (supervisor request): each CP2 reward term, the total reward, packet drop, energy
efficiency, SINR and energy use, for every agent of a final run, with the always-ACTIVE baseline on the same episodes
(run-training-baseline.py) where available.

Per episode the values are network level: mean over the SBSs and 128 steps (reward terms, SINR while serving) or
totals over them (drop = dropped / (delivered + dropped); energy efficiency = delivered bits / SBS energy).
Faint line = real per-episode value (mean over the training seeds); band = range over the seeds; bold line =
Gaussian-smoothed trend (sigma 8 episodes); dashed grey = always ACTIVE on the same episodes (with --baseline-dir).
Note: the training load is drawn from U(0.3, 2.0) every episode, so episode values move with the load; the baseline
line runs the same loads and traffic, which makes the agent-vs-baseline gap the meaningful part.

Usage: python3 plot-episode-metrics.py --final-dir results/final-v9-wl3_<time> [--baseline-dir results/training-baseline_<time>]
Writes <final-dir>/csv/training_episode_metrics.csv and <final-dir>/graphs/20_episode_*.png"""
import argparse, csv, io, json, subprocess, warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

W ={'E': 1, 'R': 1, 'L': 3, 'D': 1, 'C': 0.2}  # CP2 weights (training reward of the w_L 3 runs); v19 reads them from config.json
# 'fed-ppo-sampled' = PPO models tested with actions sampled from the policy (v19 rerun, v20 main PPO result).
LABEL = {'fed-ddqn': 'Federated DDQN', 'fed-ppo': 'Federated PPO', 'fed-ppo-sampled': 'Federated PPO (sampled)',
         'fed-qlearning': 'Federated Q-learning', 'ind-ddqn': 'Independent DDQN', 'always-active': 'Always ACTIVE'}
COLOR = {'fed-ddqn': '#1f77b4', 'fed-ppo': '#2ca02c', 'fed-ppo-sampled': '#17becf', 'fed-qlearning': '#9467bd', 'ind-ddqn': '#ff7f0e',
         'always-active': '#555555'}
PACKET_BITS = 1200 * 8
STEP_S = 0.001
MA = 25
MARK = {}  # --mark: method -> episode of the tested (early-stopped) checkpoint
# SINR quality levels (supervisor): > 15 dB Excellent, 10-15 dB Good, 5-10 dB Fair / Regular, < 5 dB Poor
SINR_LEVELS = [(15, 'Excellent > 15 dB'), (10, 'Good 10-15 dB'), (5, 'Fair 5-10 dB; Poor < 5 dB')]
SINR_TEXT = 'Excellent > 15 dB, Good 10-15 dB, Fair 5-10 dB, Poor < 5 dB'


def read_steps(run_dir):
    p = run_dir / 'steps.csv'
    if p.exists():
        return p.read_text()
    return subprocess.run(['tar', '-xJOf', str(run_dir / 'raw-logs.tar.xz'), 'steps.csv'], capture_output=True, check=True, text=True).stdout


# ---- MBS energy per episode (for network energy efficiency) ----
# Training and v19 test runs store it in summary.json (episodes[k].mbs.modeled_energy_j); older test runs only in the
# last '@FYP' line of simulator-<k>.log. Missing -> NaN, and the network EE of that episode is left out.
def mbs_energy(run_dir):
    out = {}
    s = run_dir / 'summary.json'
    if s.exists():
        for e in json.loads(s.read_text()).get('episodes', []):
            if 'modeled_energy_j' in (e.get('mbs') or {}):
                out[int(e['episode'])] = float(e['mbs']['modeled_energy_j'])
    for log in run_dir.glob('simulator-*.log'):
        ep = int(log.stem.split('-')[1])
        if ep in out:
            continue
        # the last complete '@FYP' line (a run cut off mid-write can leave a broken last line)
        for line in reversed(log.read_text().splitlines()):
            if not line.startswith('@FYP '):
                continue
            try:
                out[ep] = float(json.loads(line[5:]).get('mbs', {}).get('modeled_energy_j', float('nan')))
                break
            except json.JSONDecodeError:
                continue
    return out


def weights_of(run_dir):
    """Reward weights the run used (config.json 'weights'); the CP2 default for older runs."""
    c = run_dir / 'config.json'
    w = json.loads(c.read_text()).get('weights') if c.exists() else None
    return dict(zip('ERLDC', w)) if w else W


def per_episode(job):
    """One training (or baseline) run -> one row per episode."""
    method, seed, run_dir, weights_wl = job
    loads = {}
    if (run_dir / 'episodes.csv').exists():
        for r in csv.DictReader(open(run_dir / 'episodes.csv')):
            loads.setdefault(int(r['episode']), float(r['load']))
    mbs_j = mbs_energy(run_dir)
    w = weights_of(run_dir)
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
        # reward with the run's own weights (v19: E 1, R 2, L 3, D 2, C 0.2), and network EE = bits / (SBS + MBS energy)
        reward_w = (w['E'] * a['E'] + w['R'] * a['R'] - w['L'] * a['L'] - w['D'] * a['D'] - w['C'] * a['C']) / n
        net_j = energy_j + mbs_j.get(e, float('nan'))
        rows.append(dict(method=method, seed=seed, episode=e, load=loads.get(e, ''),
                         E=a['E'] / n, R=a['R'] / n, L=a['L'] / n, D=a['D'] / n, C=a['C'] / n,
                         reward_logged=a['reward'] / n, reward_cp2=cp2, reward_w=reward_w,
                         sbs_power_w=a['power'] / n, drop_pct=100 * a['drops'] / max(1, a['delivered'] + a['drops']),
                         ee_mbit_per_j=a['delivered'] * PACKET_BITS / energy_j / 1e6 if energy_j else 0,
                         ee_network_mbit_per_j=a['delivered'] * PACKET_BITS / net_j / 1e6 if net_j else float('nan'),
                         sinr_db=a['sinr'] / a['sinr_n'] if a['sinr_n'] else float('nan'),
                         throughput_mbps_per_sbs=a['delivered'] * PACKET_BITS / (n * STEP_S) / 1e6,  # n = SBS-steps
                         delay_ms=1000 * a['delay_sum'] / max(1, a['delivered']),
                         switches_per_sbs_per_s=a['switches'] / (n * STEP_S)))
    return rows


# ---- smoothing: the v9 moving average (user chose it over the Gaussian filter, 8 Nov) ----
# Training: trailing 25-episode moving average = mean of this episode and the 24 before it, exactly as v9.
# Milan and test seeds use a centred window instead, so the daily peaks are not shifted later in time.
# NaN episodes (e.g. no SINR when every SBS slept) are skipped, so they don't pull the line to 0.
WINDOW = 25  # episodes


def smooth(y, window=WINDOW, centered=False):
    y = np.asarray(y, float)
    ok = ~np.isnan(y)
    cs = np.concatenate([[0.0], np.cumsum(np.where(ok, y, 0.0))])
    cn = np.concatenate([[0], np.cumsum(ok)])
    i = np.arange(len(y))
    if centered:
        lo, hi = np.maximum(0, i - window // 2), np.minimum(len(y), i + window - window // 2)
    else:
        lo, hi = np.maximum(0, i - window + 1), i + 1
    n = cn[hi] - cn[lo]
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(n > 0, (cs[hi] - cs[lo]) / n, np.nan)


# ---- band: how far the seeds / models differ (v9 style) ----
# Each row of arr (one seed or model) is smoothed first; the band goes from the lowest to the highest smoothed curve.
def band(ax, x, arr, window, color, zorder=1, centered=False):
    sm = np.array([smooth(r, window, centered) for r in arr])
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        ax.fill_between(x, np.nanmin(sm, 0), np.nanmax(sm, 0), color=color, alpha=.2, lw=0, zorder=zorder)


def figure(data, key, ylabel, title, fname, out, pct_of_baseline=False, hlines=()):
    """One training graph: x = training episode. Faint dots + thin line = the real value of each episode (mean over the
    training seeds); bold line = Gaussian-smoothed trend (sigma = SIGMA episodes).
    pct_of_baseline: value as % of always ACTIVE on the same episode (100% line)."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    base = data.get('always-active', {})

    # ---- one series per agent ----
    # Real values: faint dots linked by a faint line. Smoothed trend: bold line in the same colour (legend).
    # Always ACTIVE (same loads and traffic as the agents) is drawn underneath.
    for m in [m for m in LABEL if m in data and not (pct_of_baseline and m == 'always-active')]:
        raws = []
        for s, rows in sorted(data[m].items()):
            y = np.array([r[key] for r in rows], float)
            if pct_of_baseline:
                if s not in base:
                    continue
                y = 100 * y / np.array([r[key] for r in base[s]], float)
            raws.append(y)
        if not raws:
            continue
        n = min(map(len, raws))
        x = np.arange(n)
        arr = np.array([r[:n] for r in raws])
        y = np.nanmean(arr, axis=0)
        z = 1 if m == 'always-active' else 2

        # v9 look (user chose it, 8 Nov): bold = mean of the seeds, 25-episode moving average; band = lowest to
        # highest seed after the same moving average on each seed's own curve. No faint raw line (too messy).
        # Always ACTIVE = dashed dark grey line.
        if m == 'always-active':
            ax.plot(x, smooth(y), lw=2, ls='--', color='#333333', label=LABEL[m], zorder=z + 2)
            continue
        if len(raws) > 1:
            band(ax, x, arr, WINDOW, COLOR[m], z)
        ax.plot(x, smooth(y), lw=1.8, color=COLOR[m], label=LABEL[m], zorder=z + 2)

        # the tested checkpoint (model selection), if given with --mark
        if m in MARK and MARK[m] < n:
            e = MARK[m]
            ax.plot(e, y[e], marker='*', ms=14, color=COLOR[m], mec='black', mew=.8, zorder=5)
            ax.annotate(f'tested (ep {e})', (e, y[e]), xytext=(0, 10), textcoords='offset points',
                        ha='center', va='bottom', fontsize=7.5, color=COLOR[m], fontweight='bold')

    # ---- reference lines and labels ----
    # 100% = always ACTIVE for the relative graphs; red dotted = QoS limit / SINR quality levels.
    # Grey band = the ACTIVE warm-up of DDQN and Q-learning (first 20 episodes).
    if pct_of_baseline:
        ax.axhline(100, color='#555555', ls='--', lw=1.5, label='Always ACTIVE')
    for yv, lab in hlines:
        ax.axhline(yv, color='red', ls=':', lw=1.2)
        ax.text(1.0, yv, f' {lab}', color='red', va='center', fontsize=8, transform=ax.get_yaxis_transform())
    ax.axvspan(0, 20, color='#bbbbbb', alpha=.35, lw=0, label='Warm-up')
    ax.set_xlabel('Training episode')
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8, loc='best', markerscale=2.5)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)
    return fname


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--final-dir', type=Path, required=True)
    ap.add_argument('--baseline-dir', type=Path)
    ap.add_argument('--mark', default='', help='Early-stopped methods and the episode of the tested checkpoint, e.g. fed-ddqn=200,ind-ddqn=300')
    args = ap.parse_args()
    MARK.update({m: int(e) for m, e in (kv.split('=') for kv in args.mark.split(',') if kv)})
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
    G = FIN / 'graphs' / '1-training'
    G.mkdir(parents=True, exist_ok=True)
    made = []
    # ---- graph list (short titles, units in brackets) ----
    # Reward terms are the raw terms (0..1, before weighting); the total reward uses the run's own weights.
    # Energy efficiency: SBS only = main (CP2 gives SBS power only); network EE uses the placeholder MBS power
    # (= the SBS model, not in CP2), so it is an extra marked "assumed MBS power" (user decision 8 Nov 2026).
    for k, name, title in [('E', 'energy', 'Reward term E (energy)'), ('R', 'throughput', 'Reward term R (throughput)'),
                           ('L', 'packet_loss', 'Reward term L (packet loss)'), ('D', 'delay', 'Reward term D (delay)'),
                           ('C', 'switching', 'Reward term C (switching)')]:
        made.append(figure(data, k, f'Term {k} (per SBS per step)', title, f'20_episode_term_{k}_{name}.png', G))
    made.append(figure(data, 'reward_w', 'Reward (per SBS per step)', 'Total reward', '20_episode_reward.png', G))
    made.append(figure(data, 'drop_pct', 'Packet drop (%)', 'Packet drop', '20_episode_packet_drop.png', G,
                       hlines=[(5, 'QoS limit 5%')]))
    made.append(figure(data, 'ee_mbit_per_j', 'SBS EE (Mbit/J)', 'SBS energy efficiency', '20_episode_energy_efficiency.png', G))
    made.append(figure(data, 'ee_mbit_per_j', 'SBS EE (% of always ACTIVE)', 'SBS energy efficiency vs always ACTIVE',
                       '20_episode_energy_efficiency_pct.png', G, pct_of_baseline=True))
    made.append(figure(data, 'ee_network_mbit_per_j', 'Network EE (Mbit/J)', 'Network EE (assumed MBS power)',
                       '20_episode_energy_efficiency_network.png', G))
    made.append(figure(data, 'sbs_power_w', 'SBS energy use (% of always ACTIVE)', 'SBS energy use vs always ACTIVE',
                       '20_episode_energy_use_pct.png', G, pct_of_baseline=True))
    made.append(figure(data, 'sbs_power_w', 'SBS power (W)', 'SBS power', '20_episode_sbs_power.png', G))
    made.append(figure(data, 'sinr_db', 'SINR (dB)', 'SINR while serving', '20_episode_sinr.png', G, hlines=SINR_LEVELS))
    print('written csv/training_episode_metrics.csv and', ', '.join(made))

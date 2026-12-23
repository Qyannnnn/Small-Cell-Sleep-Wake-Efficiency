"""Training graph of the per-user downlink SINR from its SBS, S / (I + N) (27 Nov 2026; user: "make the graph using
this" - the paper-style user SINR instead of the served-SINR graph).

Per training episode: the mean (in dB) over the users of each user's SINR on its SERVING link (default, user 27 Nov:
formula of Razzac et al. 2023 [29] Eq. 2 - the serving BS is the user's SBS if it served the user in the episode,
otherwise the MBS) or, with --link sbs, on the SBS link only (users of a sleeping SBS left out; shows the interference
drop when neighbours sleep). Values from the simulator UE_SUMMARY lines (linear mean over the steps, in dB). Same v9 look as the other training graphs (25-episode moving
average, bold = mean of the 5 seeds, band = lowest to highest seed) with the SINR class lines (excellent >= 20,
good 13-20, fair 0-13, poor < 0 dB) and Always ACTIVE (replay of the same training episodes) as the dashed line.
Writes 02_user_sinr.png into each graph set (it replaces 02_served_sinr.png) and a cache of the per-episode values
(csv/user_sinr_episodes.csv), so each run is parsed once.
Usage: .venv/bin/python plot-v22b-ue-sinr-training.py --final-dir results/final-v22b_20261125-1338
          --graphs-root results/v22b-training-graphs-ppofix_20261127-1215 [--sets all-vne all-vn ppo-compare-fed ...]
"""
import argparse
import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('ptr', HERE / 'plot-v22b-training.py')
ptr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ptr)
tr = ptr.tr
LINE = re.compile(r'UE_SUMMARY ue=\d+ sbs=\d+ sinr_db=(\S+) delivered=\d+ dropped=\d+ mbs_sinr_db=(\S+)')
LINK = 'serving'   # set in main: 'serving' (main figure) or 'sbs' (SBS link only)


# ---- user SINR definition ----
# Serving link (Razzac et al. 2023 [29], Eq. 2; Tao et al. 2019): SINR_u = P_x G_x,u / (noise + sum over the other
# ACTIVE BSs y of P_y G_y,u), x = the BS serving the user: its SBS if the SBS served it in the episode, otherwise the
# MBS (a sleeping SBS hands its users to the MBS). The ns-3 NR PHY computes exactly this S / (I + N) per received
# transmission; UE_SUMMARY gives per user and episode the linear mean in dB for the SBS link and for the MBS link.
def user_values(text):
    vals = []
    for sbs, mbs in LINE.findall(text):
        sbs, mbs = float(sbs), float(mbs)
        if sbs > -999:
            vals.append(sbs)
        elif LINK == 'serving' and mbs > -999:
            vals.append(mbs)
    return vals


# ---- one run folder -> mean user SINR per episode ----

def user_sinr(run_dir, first=0):
    out = {}
    for f in run_dir.glob('simulator-*.stderr'):
        vals = user_values(f.read_text(errors='ignore'))
        if vals:
            out[first + int(f.stem.split('-')[1])] = float(np.mean(vals))
    return pd.Series(out).sort_index()


def replay_sinr(final, seed):
    parts = [user_sinr(d, int(d.name.rsplit('-ep', 1)[1]))
             for d in sorted((final / 'replay').glob(f'always-active-seed{seed}-ep*')) if d.is_dir()]
    return pd.concat(parts).sort_index()


# ---- main ----

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--final-dir', type=Path, required=True)
    ap.add_argument('--graphs-root', type=Path, required=True)
    ap.add_argument('--sets', nargs='+', default=['all-vne', 'all-vn', 'ppo-compare-fed', 'ppo-compare-ind'])
    ap.add_argument('--link', choices=['serving', 'sbs'], default='serving',
                    help='serving = SBS if awake else MBS (main figure, 02_user_sinr.png); sbs = SBS link only '
                         '(interference figure, 02b_user_sinr_sbs_link.png)')
    args = ap.parse_args()
    LINK = args.link
    fname = '02_user_sinr.png' if LINK == 'serving' else '02b_user_sinr_sbs_link.png'
    title = 'User downlink SINR (serving link)' if LINK == 'serving' else 'User downlink SINR (SBS link only)'
    cache = {}

    for set_name in args.sets:
        # legend order PPO -> DDQN -> Q-learning -> Always ACTIVE (user, 27 Nov)
        base_label = {'fed-ppo': 'Federated PPO', 'ind-ppo': 'Independent PPO', 'fed-ddqn': 'Federated DDQN',
                      'ind-ddqn': 'Independent DDQN', 'fed-qlearning': 'Federated Q-learning',
                      'always-active': 'Always ACTIVE'}
        tr.LABEL = dict(base_label)
        tr.COLOR = {'fed-ddqn': '#1f77b4', 'ind-ddqn': '#ff7f0e', 'fed-ppo': '#2ca02c', 'ind-ppo': '#d62728',
                    'fed-qlearning': '#9467bd', 'always-active': '#333333'}
        where = ptr.choose_set(set_name)
        runs = {}
        for key, (folder, method) in where.items():
            for s in ptr.SEEDS if hasattr(ptr, 'SEEDS') else [13, 10013, 20013, 30013, 40013]:
                run = args.final_dir / folder / f'{method}-seed{s}'
                if run not in cache:
                    cache[run] = user_sinr(run)
                    print('parsed', folder, run.name, flush=True)
                runs[(key, str(s))] = pd.DataFrame({'user_sinr_db': cache[run]})
        for s in [13, 10013, 20013, 30013, 40013]:
            if ('replay', s) not in cache:
                cache[('replay', s)] = replay_sinr(args.final_dir, s)
            runs[('always-active', str(s))] = pd.DataFrame({'user_sinr_db': cache[('replay', s)]})

        out = args.graphs_root / set_name
        (out / 'csv').mkdir(parents=True, exist_ok=True)
        pd.concat(runs, names=['method', 'seed', 'episode']).to_csv(out / 'csv' / f'user_sinr_episodes_{LINK}.csv')
        tr.figure(runs, 'user_sinr_db', 'User SINR, S / (I + N) (dB)', title, fname, out / 'graphs',
                  classes=True, ylim=(-3, 35))
        old = out / 'graphs' / '02_served_sinr.png'
        if old.exists():
            old.rename(out / 'graphs' / 'old_02_served_sinr.png')
        last = {k: v['user_sinr_db'].loc[950:999].mean() for k, v in runs.items()}
        print(set_name, 'last 50 episodes, mean user SINR (dB):',
              {m: round(np.mean([v for (mm, _), v in last.items() if mm == m]), 1) for m in tr.LABEL if
               any(mm == m for mm, _ in last)}, flush=True)

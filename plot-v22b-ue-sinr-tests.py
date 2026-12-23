"""Test graphs of the per-user downlink SINR from its SBS, S / (I + N), against the test episode (27 Nov 2026; user:
"show graph like SINR dB and episode"), in the same look as the other test graphs (plot-v21-tests.py: centred moving
average over test episodes, bold = mean of the 5 training seeds, band = lowest to highest seed, Always ACTIVE dashed)
with the SINR class lines.
Per test episode: mean (dB) over the users of each user's SINR on its SERVING link (default; Razzac et al. 2023 [29]
Eq. 2: its SBS if the SBS served it in the episode, otherwise the MBS) or, with --link sbs, the SBS link only (users
on the MBS the whole episode left out). Simulator UE_SUMMARY lines. Methods: PPO = the fixed PPO (value norm + entropy 0.05), DDQN,
Q-learning, Always ACTIVE; legend order PPO -> DDQN -> Q-learning.
Sets: load0.3 / load0.5 / load1.0 (150 test episodes each), merged (the three one after the other, 450), milan (1,008
ten-minute slots, 8 chunks). A set is drawn only when every model has finished it.
Usage: .venv/bin/python plot-v22b-ue-sinr-tests.py --final-dir results/final-v22b_20261125-1338 --out results/<folder>
       [--sets load0.3 load0.5 load1.0 merged milan]
"""
import argparse
import functools
import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('pt', HERE / 'plot-v21-tests.py')
pt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pt)
tr = pt.tr
LINE = re.compile(r'UE_SUMMARY ue=\d+ sbs=\d+ sinr_db=(\S+) delivered=\d+ dropped=\d+ mbs_sinr_db=(\S+)')
LINK = 'serving'   # set in main: 'serving' (main) or 'sbs' (SBS link only)


# ---- user SINR definition (Razzac et al. 2023 [29], Eq. 2): S / (I + N) on the user's serving BS ----
# Serving BS = its SBS if the SBS served it in the episode, otherwise the MBS (sleeping SBS -> user on the MBS).
def user_values(text):
    vals = []
    for sbs, mbs in LINE.findall(text):
        sbs, mbs = float(sbs), float(mbs)
        if sbs > -999:
            vals.append(sbs)
        elif LINK == 'serving' and mbs > -999:
            vals.append(mbs)
    return vals
SEEDS = [13, 10013, 20013, 30013, 40013]
METHODS = {   # key: (label, colour, tests folder, run prefix) - order PPO, DDQN, Q-learning
    'fed-ppo': ('Federated PPO + VN + ent 0.05', '#2ca02c', 'tests-ppo-fix-ent0.05', 'fed-ppo'),
    'ind-ppo': ('Independent PPO + VN + ent 0.05', '#d62728', 'tests-ppo-fix-ent0.05', 'ind-ppo'),
    'fed-ddqn': ('Federated DDQN', '#1f77b4', 'tests', 'fed-ddqn'),
    'ind-ddqn': ('Independent DDQN', '#ff7f0e', 'tests', 'ind-ddqn'),
    'fed-qlearning': ('Federated Q-learning', '#9467bd', 'tests', 'fed-qlearning')}
SETS = {   # name: (parts [(sub folder pattern, episode offset)], moving-average window, title, x label)
    'load0.3': ([('load0.3/{n}', 0)], 11, 'load 0.3', 'Test episode'),
    'load0.5': ([('load0.5/{n}', 0)], 11, 'load 0.5', 'Test episode'),
    'load1.0': ([('load1.0/{n}', 0)], 11, 'load 1.0', 'Test episode'),
    'merged': ([('load0.3/{n}', 0), ('load0.5/{n}', 150), ('load1.0/{n}', 300)], 11, 'loads 0.3 + 0.5 + 1.0',
               'Test episode (150 per load: 0.3, 0.5, 1.0)'),
    'milan': ([(f'milan/{{n}}-rows{a:04d}', a) for a in range(0, 1008, 126)], 7, 'Milan week',
              'Milan episode (10-minute slot, 4-10 Nov 2013)')}


# ---- one test folder -> mean user SINR per episode ----

def user_sinr(folder, offset):
    out = {}
    for f in folder.glob('simulator-*.stderr'):
        vals = user_values(f.read_text(errors='ignore'))
        if vals:
            out[offset + int(f.stem.split('-')[1])] = float(np.mean(vals))
    return pd.Series(out, dtype=float)


def done(p):
    return (p / 'summary.json').exists() and '"PASS"' in (p / 'summary.json').read_text()


def read(final, folder, name, parts):
    paths = [(final / folder / p.format(n=name), off) for p, off in parts]
    if not all(done(p) for p, _ in paths):
        return None
    return pd.DataFrame({'user_sinr_db': pd.concat([user_sinr(p, off) for p, off in paths]).sort_index()})


# ---- main ----

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--final-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--sets', nargs='+', default=list(SETS))
    ap.add_argument('--link', choices=['serving', 'sbs'], default='serving')
    ap.add_argument('--fix', choices=['vn', 'vne'], default='vn', help='PPO version (vn = official, user 27 Nov)')
    args = ap.parse_args()
    LINK = args.link
    if args.fix == 'vn':
        METHODS['fed-ppo'] = ('Federated PPO + VN', '#2ca02c', 'tests-ppo-fix', 'fed-ppo')
        METHODS['ind-ppo'] = ('Independent PPO + VN', '#d62728', 'tests-ppo-fix', 'ind-ppo')
    suffix = '' if LINK == 'serving' else '_sbs_link'
    link_tag = 'serving link' if LINK == 'serving' else 'SBS link only'
    tr.LABEL = {k: v[0] for k, v in METHODS.items()} | {'always-active': 'Always ACTIVE'}
    tr.COLOR = {k: v[1] for k, v in METHODS.items()} | {'always-active': '#333333'}
    tr.WARMUP = 0

    for set_name in args.sets:
        parts, win, tag, xlabel = SETS[set_name]
        runs, missing = {}, []
        aa = read(args.final_dir, 'tests', 'always-active', parts)
        for key, (label, _, folder, prefix) in METHODS.items():
            for s in SEEDS:
                d = read(args.final_dir, folder, f'{prefix}-seed{s}', parts)
                if d is None:
                    missing.append(f'{prefix}-seed{s}')
                runs[(key, str(s))] = d
        if aa is None or missing:
            print(f'{set_name}: not finished yet ({len(missing)} runs) - skipped')
            continue
        for s in SEEDS:
            runs[('always-active', str(s))] = aa
        out = args.out / set_name
        out.mkdir(parents=True, exist_ok=True)
        tr.smooth = functools.partial(pt.pem.smooth, window=win, centered=True)
        tr.XLABEL = xlabel
        tr.figure(runs, 'user_sinr_db', 'User SINR, S / (I + N) (dB)', f'User downlink SINR, {link_tag} ({tag})',
                  f'user_sinr_episode{suffix}.png', out, classes=True, ylim=(-3, 35))
        means = {k: round(float(np.mean([runs[(k, str(s))]['user_sinr_db'].mean() for s in SEEDS])), 1)
                 for k in list(METHODS) + ['always-active']}
        print(set_name, 'mean user SINR (dB):', means)

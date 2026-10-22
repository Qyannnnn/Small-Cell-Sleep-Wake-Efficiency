"""v8 vs v9 (both arms) side by side, and per-seed drop/saving. Reads csv/ of each folder; writes compare_v8_v9.csv/.txt
and per_seed_v8_v9.txt next to this script. Synthetic = loads 0.1/0.3/0.5/1 (mean over loads), Milan = 4-10 Nov 2013."""
import csv, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parent; R = HERE.parent.parent
RUNS = [('v8', '3', 'final-v8-wl3_20261019-1058'), ('v9', '3', 'final-v9-wl3_20261019-1120'),
        ('v8', '6', 'final-v8-wl6_20261019-1058'), ('v9', '6', 'final-v9-wl6_20261019-1120')]
COLS = [('train_reward', 'train reward (own w_L)', 3), ('eval_reward', 'test reward (CP2 w)', 3), ('saving', 'saving %', 1),
        ('drop', 'drop %', 1), ('worst_drop', 'worst-seed drop %', 1), ('loads_ok', 'loads mean drop<=5% (of 4)', 0),
        ('m_saving', 'Milan saving %', 1), ('m_drop', 'Milan drop %', 1), ('m_slots', 'Milan slots >5% drop (%)', 1),
        ('m_reward', 'Milan reward (CP2 w)', 3)]
out, txt = [], []
for wl in '36':
    txt.append(f'=== shared w_L {wl}: v8 (v5 grid, 4 DDQN / 2 PPO / 4 Q settings) -> v9 (8 settings per agent, 3 seeds)')
    txt.append(f"{'method':14s}" + ''.join(f'{h[:26]:>28s}' for _, h, _ in COLS))
    ov = {v: {r['method']: r for r in csv.DictReader(open(R / f / 'csv' / 'comparison_overview.csv'))} for v, w, f in RUNS if w == wl}
    for m in ['fed-ddqn', 'fed-ppo', 'fed-qlearning', 'ind-ddqn', 'always-active']:
        cells = []
        for k, _, d in COLS:
            a, b = ov['v8'][m].get(k, 'nan'), ov['v9'][m].get(k, 'nan')
            out.append(dict(w_loss=wl, method=m, metric=k, v8=a, v9=b))
            fa, fb = float(a or 'nan'), float(b or 'nan')
            cells.append(f'{fa:.{d}f} -> {fb:.{d}f}')
        txt.append(f'{m:14s}' + ''.join(f'{c:>28s}' for c in cells))
    txt.append('')
with open(HERE / 'compare_v8_v9.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
(HERE / 'compare_v8_v9.txt').write_text('\n'.join(txt) + '\n')
print('\n'.join(txt))

ps = []
for v, wl, F in RUNS:
    ps.append(f'== {v} w_L {wl} ({F}): drop % per seed at loads 0.1/0.3/0.5/1 | mean saving % || Milan week drop %, saving %')
    rows = list(csv.DictReader(open(R / F / 'csv' / 'evaluation_by_seed.csv')))
    mil = list(csv.DictReader(open(R / F / 'csv' / 'milan_by_seed.csv')))
    for m in ['fed-ddqn', 'fed-ppo', 'fed-qlearning', 'ind-ddqn']:
        for s in sorted({r['seed'] for r in rows if r['method'] == m}):
            ev = {r['load']: r for r in rows if r['method'] == m and r['seed'] == s}
            ls = ['0.1', '0.3', '0.5', '1']
            mm = [r for r in mil if r['method'] == m and r['seed'] == s]
            ps.append(f"  {m:14s} {s:6s} drop {' '.join(f'{100 * float(ev[l][chr(100) + 'rop_rate']):5.1f}' for l in ls)}"
                      f" | save {st.mean(float(ev[l]['sbs_energy_saving_pct']) for l in ls):5.1f}"
                      f" || milan drop {100 * st.mean(float(r['drop_rate']) for r in mm):4.1f} save {st.mean(float(r['sbs_energy_saving_pct']) for r in mm):5.1f}")
(HERE / 'per_seed_v8_v9.txt').write_text('\n'.join(ps) + '\n')
